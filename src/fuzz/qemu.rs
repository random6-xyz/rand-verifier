// ── qemu guest kernel column (9p share batch protocol) ──────────────────────

//! Kernel-verdict queries via a qemu guest running the bpf-next kernel
//! (AGENTS.md: campaigns run against a self-built kernel in qemu, no
//! host privileges needed). The host drops program batches into a 9p
//! share; the guest's init loop runs `/sbin/agent` per file and writes
//! the verdict back. Shared by the fuzz campaign runner (bin/fuzz.rs)
//! and the reducer (bin/reduce.rs, issue #114).
//!
//! Completion protocol (markerless, race-free over the 9p share): the
//! host waits until `job/` is empty (the guest consumed the previous
//! batch), clears stale results, writes the new batch, and polls until
//! every job has its `out/<name>.out` and `job/` is empty again. No
//! batch-done marker exists, so host and guest never churn the same
//! file. (A shared batch-done marker races badly over the 9p share:
//! the guest's stale dentry cache can make its touch fail with ENOENT
//! or hide the host's deletions, stalling the host for its full
//! 60s/300s wait.)

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::diff::SideVerdict;
use crate::klog::categorize_reason;

/// qemu batch size: programs sent to the guest per round-trip.
pub const QEMU_BATCH: usize = 100;

/// The script the guest runs for one batch: verify every job file,
/// write `out/<name>.out`.
///
/// `timeout 30` guards the guest kernel verifier: a pathological
/// program can keep BPF_PROG_LOAD busy for minutes (speculative
/// paths, complexity explosions), which would stall the host's 300s
/// batch deadline and skip the whole batch tail. When the timeout
/// kills the agent, write an explicit marker so the host's result
/// polling terminates quickly instead of waiting out its 300s
/// deadline.
pub const QEMU_RUN_SCRIPT: &str = r###"#!/bin/sh
STRICT=""
[ -f /mnt/host/strict ] && STRICT="--strict"
export AGENT_LOG_DIR=/mnt/host/out
# Record the guest CPU count for kernel-column provenance (#203): the
# bpf_get_smp_processor_id (helper 8) return range is [0, nr_cpu_ids-1].
grep -c ^processor /proc/cpuinfo > /mnt/host/guest-nr-cpus 2>/dev/null
# Force a fresh 9p readdir of the job dir BEFORE reading the manifest:
# the 9p client can serve a stale directory listing, so a job file
# written just now may not appear in a glob yet. An explicit ls
# refreshes the readdir cache so the manifest-driven opens below see
# every file (stale listings surfaced as REJECT cannot-read job file
# errno=2).
ls -la /mnt/host/job/ > /mnt/host/out/.diag-jobls 2>&1
ls /mnt/host/job/ >/dev/null 2>&1
id > /mnt/host/out/.diag-id 2>&1
ls -la /sbin/agent >> /mnt/host/out/.diag-id 2>&1
id /sbin/agent >> /mnt/host/out/.diag-id 2>&1 || true
# security_model=none can map host files to non-root guest ownership
# even though we run as root, so make the batch world-readable/writable
# before opening it (EACCES used to surface as cannot-read errno=13).
chmod 777 /mnt/host/job /mnt/host/out 2>/dev/null
for f in /mnt/host/job/*.bin; do chmod 666 "$f" 2>/dev/null; done
# Process exactly the job files listed in /mnt/host/manifest (one name
# per line). The manifest is a plain file the host writes AFTER all
# job/*.bin are on disk, so we never depend on 9p directory readdir
# visibility — the guest opens the manifest by path, which is reliable
# even when readdir lags.
if [ -f /mnt/host/manifest ]; then
    while IFS= read -r name; do
        [ -n "$name" ] || continue
        f="/mnt/host/job/$name.bin"
        [ -e "$f" ] || continue
        chmod 666 "$f" "$f.maps" "$f.progtype" "$f.flags" "$f.testrun" 2>/dev/null
        timeout 30 /sbin/agent "$f" $STRICT > "/mnt/host/out/$name.out" 2>&1
        rc=$?
        if [ $rc -eq 124 ]; then
            echo "AGENT-TIMEOUT" > "/mnt/host/out/$name.out"
        fi
        rm -f "$f" "$f.maps" "$f.progtype" "$f.flags" "$f.testrun"
    done < /mnt/host/manifest
fi
# tell the host this batch is fully consumed. The host waits for every
# out file, not for this marker, so a slow file cannot strand a job.
touch /mnt/host/batch-done
"###;

/// Batch kernel-verdict queries to the qemu guest via the 9p share:
/// the guest's init loop picks up `job/<name>.bin`, runs the agent,
/// and writes the verdict to `out/<name>.out`. The host polls until
/// every result is back (or times out), then classifies.
pub struct QemuBatch {
    tx: std::sync::mpsc::Sender<QemuRequest>,
    handle: Option<std::thread::JoinHandle<()>>,
    /// Batches that needed the one-shot retry (#142).
    retries: Arc<AtomicUsize>,
}

/// The guest CPU count recorded by the guest run script
/// (`guest-nr-cpus` in the 9p share, #203): the kernel's `nr_cpu_ids`
/// for the kernel column (the helper 8 return is `[0, nr_cpu_ids - 1]`).
/// `None` when the guest has not written it yet.
pub fn read_guest_nr_cpus(dir: &Path) -> Option<u32> {
    let text = fs::read_to_string(dir.join("guest-nr-cpus")).ok()?;
    text.trim().parse::<u32>().ok().filter(|n| *n >= 1)
}

/// Per-job loader metadata staged as sidecars next to `job/<name>.bin`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QemuJobMeta {
    /// Raw JSON sidecar bytes written to `job/<name>.bin.maps`.
    pub maps: Option<Vec<u8>>,
    /// Program type written to `job/<name>.bin.progtype`.
    pub prog_type: Option<String>,
    /// Program flags written to `job/<name>.bin.flags`.
    pub prog_flags: Option<String>,
    /// `BPF_PROG_TEST_RUN` input JSON written to `job/<name>.bin.testrun`.
    pub testrun: Option<Vec<u8>>,
}

/// One guest kernel result, including the optional verifier log and
/// the optional `TESTRUN {json}` observation line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QemuAskResult {
    pub verdict: SideVerdict,
    pub message: Option<String>,
    pub insn_idx: Option<u32>,
    pub log: Option<String>,
    pub testrun: Option<serde_json::Value>,
}

impl QemuAskResult {
    fn skipped(message: impl Into<String>, log: Option<String>) -> Self {
        Self {
            verdict: SideVerdict::Skipped,
            message: Some(message.into()),
            insn_idx: None,
            log,
            testrun: None,
        }
    }
}

/// One queued query: program bytes + metadata + the reply channel.
struct QueuedJob {
    name: String,
    bytes: Vec<u8>,
    meta: QemuJobMeta,
    want_log: bool,
    resp: std::sync::mpsc::Sender<QemuAskResult>,
}

enum QemuRequest {
    Job(QueuedJob),
    Flush(std::sync::mpsc::Sender<()>),
}

impl QemuBatch {
    pub fn new(dir: PathBuf, strict: bool) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_dir = dir.clone();
        let retries = Arc::new(AtomicUsize::new(0));
        let worker_retries = Arc::clone(&retries);
        let handle =
            std::thread::spawn(move || qemu_worker(worker_dir, strict, rx, worker_retries));
        Self {
            tx,
            handle: Some(handle),
            retries,
        }
    }

    /// How many batches needed the one-shot consume retry (#142).
    pub fn retries(&self) -> usize {
        self.retries.load(Ordering::Relaxed)
    }

    /// Queue one program and block until the guest kernel verdict is
    /// back. The worker batches queries and flushes them to the guest
    /// every [`QEMU_BATCH`] jobs or ~30ms, whichever comes first.
    pub fn ask(
        &mut self,
        name: &str,
        bytes: &[u8],
    ) -> anyhow::Result<(SideVerdict, Option<String>, Option<u32>)> {
        let result = self.ask_meta(name, bytes, QemuJobMeta::default(), false)?;
        Ok((result.verdict, result.message, result.insn_idx))
    }

    /// Queue one program with per-job loader metadata and optionally
    /// retrieve its full verifier log from `out/<name>.log`.
    pub fn ask_meta(
        &mut self,
        name: &str,
        bytes: &[u8],
        meta: QemuJobMeta,
        want_log: bool,
    ) -> anyhow::Result<QemuAskResult> {
        let (rtx, rrx) = std::sync::mpsc::channel();
        self.tx.send(QemuRequest::Job(QueuedJob {
            name: name.to_string(),
            bytes: bytes.to_vec(),
            meta,
            want_log,
            resp: rtx,
        }))?;
        Ok(rrx.recv()?)
    }

    /// Enqueue every job before awaiting any result, so the worker can
    /// batch up to [`QEMU_BATCH`] jobs in one guest round-trip. Results
    /// are returned in input order.
    pub fn ask_batch(
        &mut self,
        jobs: &[(String, Vec<u8>, QemuJobMeta)],
        want_log: bool,
    ) -> anyhow::Result<Vec<QemuAskResult>> {
        let mut receivers = Vec::with_capacity(jobs.len());
        for (name, bytes, meta) in jobs {
            let (rtx, rrx) = std::sync::mpsc::channel();
            self.tx.send(QemuRequest::Job(QueuedJob {
                name: name.clone(),
                bytes: bytes.clone(),
                meta: meta.clone(),
                want_log,
                resp: rtx,
            }))?;
            receivers.push(rrx);
        }
        let mut results = Vec::with_capacity(receivers.len());
        for rrx in receivers {
            results.push(rrx.recv()?);
        }
        Ok(results)
    }

    /// Flush any remaining tail batch (campaign end).
    pub fn flush(&mut self) -> anyhow::Result<()> {
        let (rtx, rrx) = std::sync::mpsc::channel();
        self.tx.send(QemuRequest::Flush(rtx))?;
        rrx.recv()?;
        Ok(())
    }
}

impl Drop for QemuBatch {
    fn drop(&mut self) {
        // disconnect the channel so the worker drains and exits: send the
        // flush signal, then drop our sender so the worker's recv_timeout
        // loop sees the disconnect and terminates (without dropping the
        // sender first, join() hangs forever — the channel stays open).
        let _ = self
            .tx
            .send(QemuRequest::Flush(std::sync::mpsc::channel().0));
        drop(std::mem::replace(
            &mut self.tx,
            std::sync::mpsc::channel().0,
        ));
        let _ = self.handle.take().map(|h| h.join());
    }
}

/// Worker thread: collect queries, flush them to the guest in batches,
/// and deliver every verdict to its query channel.
fn qemu_worker(
    dir: PathBuf,
    strict: bool,
    rx: std::sync::mpsc::Receiver<QemuRequest>,
    retries: Arc<AtomicUsize>,
) {
    let mut pending: Vec<QueuedJob> = Vec::new();
    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(30)) {
            Ok(QemuRequest::Job(job)) => {
                pending.push(job);
                if pending.len() >= QEMU_BATCH {
                    flush_batch(&dir, strict, &mut pending, &retries);
                }
            }
            Ok(QemuRequest::Flush(resp)) => {
                flush_batch(&dir, strict, &mut pending, &retries);
                let _ = resp.send(());
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if !pending.is_empty() {
                    flush_batch(&dir, strict, &mut pending, &retries);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                flush_batch(&dir, strict, &mut pending, &retries);
                break;
            }
        }
    }
}

/// Send one batch to the guest and deliver the parsed verdicts.
///
/// A batch the guest did not fully consume (9p readdir races, a slow
/// tail) is retried once with only the missing jobs (#142). The retry
/// count is exposed for the campaign summary.
fn flush_batch(dir: &Path, strict: bool, pending: &mut Vec<QueuedJob>, retries: &AtomicUsize) {
    if pending.is_empty() {
        return;
    }
    let job = dir.join("job");
    let out = dir.join("out");
    if fs::create_dir_all(&job).is_err() || fs::create_dir_all(&out).is_err() {
        fail_all(pending, "qemu: cannot create share dirs", &out);
        return;
    }

    // wait until the guest consumed the previous batch: job/ empty AND
    // the guest's run.sh has finished (batch-done marker). The marker
    // closes the race where a slow guest is still processing the
    // previous batch while we clear job/ and out/ below — that used to
    // surface as REJECT cannot-read job file errno=2 for the tail of
    // the next batch.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while job_has_files(&job) || dir.join("batch-done").exists() {
        if std::time::Instant::now() > deadline {
            eprintln!("qemu: previous batch never consumed; clearing job dir");
            clear_dir(&job);
            let _ = fs::remove_file(dir.join("batch-done"));
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    let jobs: Vec<(String, Vec<u8>, QemuJobMeta)> = pending
        .iter()
        .map(|queued| {
            (
                queued.name.clone(),
                queued.bytes.clone(),
                queued.meta.clone(),
            )
        })
        .collect();
    let names: Vec<String> = jobs.iter().map(|(name, _, _)| name.clone()).collect();
    if !write_batch(dir, strict, &jobs, true) {
        fail_all(pending, "qemu: cannot write batch", &out);
        return;
    }
    let mut round = 0;
    loop {
        let timeout = if round == 0 { 300 } else { 120 };
        let complete = wait_for_results(dir, &names, timeout);
        if complete {
            break;
        }
        // one retry with only the missing jobs: the guest consumed the
        // rest, so their out files must survive the re-arm
        let missing: Vec<String> = names
            .iter()
            .filter(|name| !out.join(format!("{name}.out")).is_file())
            .cloned()
            .collect();
        if round > 0 || missing.is_empty() {
            eprintln!("qemu: timeout waiting for {} result(s)", missing.len());
            break;
        }
        eprintln!("qemu: {} job(s) not consumed; retrying once", missing.len());
        retries.fetch_add(1, Ordering::Relaxed);
        clear_dir(&job);
        let _ = fs::remove_file(dir.join("batch-done"));
        let retry_jobs: Vec<(String, Vec<u8>, QemuJobMeta)> = jobs
            .iter()
            .filter(|(name, _, _)| missing.contains(name))
            .cloned()
            .collect();
        if !write_batch(dir, strict, &retry_jobs, false) {
            eprintln!("qemu: cannot write retry batch");
            break;
        }
        round = 1;
    }

    // parse the results and reply
    for queued in pending.drain(..) {
        let p = out.join(format!("{}.out", queued.name));
        // the guest may still be writing the last file: retry a few
        // times before giving up
        let mut parsed = None;
        let mut text = String::new();
        for _ in 0..10 {
            text = fs::read_to_string(&p).unwrap_or_default();
            if text.trim().is_empty() {
                std::thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }
            parsed = parse_agent_verdict(&text);
            break;
        }
        let first_line = text
            .lines()
            .next()
            .map(|l| l.to_string())
            .unwrap_or_else(|| "<no file>".into());
        let _ = fs::remove_file(&p);
        let log = take_log(&out, &queued.name, queued.want_log);
        let testrun = parse_testrun_line(&text);
        match parsed {
            Some((verdict, message, insn_idx)) => {
                let _ = queued.resp.send(QemuAskResult {
                    verdict,
                    message,
                    insn_idx,
                    log,
                    testrun,
                });
            }
            None => {
                eprintln!("qemu: parse failure for {}: {first_line:?}", queued.name);
                let _ = queued
                    .resp
                    .send(QemuAskResult::skipped("qemu: parse/read failure", log));
            }
        }
    }
    // signal the guest we parsed everything: remove the batch-done
    // marker so the next flush_batch's wait loop passes immediately,
    // and remove run.sh/batch-ready/manifest so the guest does not
    // re-run the same batch (it must not delete them itself — by-name
    // removal would also delete the NEXT batch's files, stranding its
    // jobs).
    let _ = fs::remove_file(dir.join("batch-done"));
    let _ = fs::remove_file(dir.join("run.sh"));
    let _ = fs::remove_file(dir.join("batch-ready"));
    let _ = fs::remove_file(dir.join("manifest"));
}

/// Write job files and sidecars, the manifest, run.sh and batch-ready.
/// `clear_out` drops stale verdict files and sidecars from the previous
/// batch (false on a retry, where the completed results must stay).
fn write_batch(
    dir: &Path,
    strict: bool,
    jobs: &[(String, Vec<u8>, QemuJobMeta)],
    clear_out: bool,
) -> bool {
    let job = dir.join("job");
    let out = dir.join("out");
    if fs::create_dir_all(&job).is_err() || fs::create_dir_all(&out).is_err() {
        return false;
    }
    // strict mode is signalled to the guest via a marker file
    let strict_marker = dir.join("strict");
    if strict {
        let _ = fs::write(&strict_marker, b"1");
    } else {
        let _ = fs::remove_file(&strict_marker);
    }
    // stale markers from a previous batch would make the guest re-run
    // the old run.sh, so clear them before writing anything
    let _ = fs::remove_file(dir.join("batch-ready"));
    let _ = fs::remove_file(dir.join("run.sh"));
    let _ = fs::remove_file(dir.join("manifest"));
    if clear_out {
        clear_dir(&out);
        clear_sidecars(&job);
    }

    // write the batch: job files, then a manifest listing them, then
    // the run script + batch-ready marker. The guest reads the
    // manifest by path (reliable) instead of globbing job/ (9p
    // readdir can lag and miss fresh files).
    let mut manifest = String::new();
    for (name, bytes, meta) in jobs {
        let p = job.join(format!("{name}.bin"));
        // security_model=none can surface host files to the guest with
        // ownership the guest cannot read even as root (EACCES); force
        // world-read/write so the guest agent can always open them.
        if !write_job_file(&p, bytes) {
            return false;
        }
        let sidecars = [
            (format!("{name}.bin.maps"), meta.maps.as_deref()),
            (
                format!("{name}.bin.progtype"),
                meta.prog_type.as_deref().map(str::as_bytes),
            ),
            (
                format!("{name}.bin.flags"),
                meta.prog_flags.as_deref().map(str::as_bytes),
            ),
            (format!("{name}.bin.testrun"), meta.testrun.as_deref()),
        ];
        for (file, data) in sidecars {
            let sidecar = job.join(file);
            match data {
                Some(data) => {
                    if !write_job_file(&sidecar, data) {
                        return false;
                    }
                }
                None => {
                    let _ = fs::remove_file(&sidecar);
                }
            }
        }
        manifest.push_str(name);
        manifest.push('\n');
    }
    if fs::write(dir.join("manifest"), manifest.as_bytes()).is_err() {
        return false;
    }
    if fs::write(dir.join("run.sh"), QEMU_RUN_SCRIPT).is_err() {
        return false;
    }
    // batch-ready tells the guest that every job/*.bin and the
    // manifest are on disk. The guest only runs run.sh when
    // batch-ready exists, so it never sees a half-written batch.
    //
    // give the 9p server a moment to settle the freshly written files
    // (metadata/ownership) before the guest opens them; opening too
    // early surfaced as EACCES (errno=13) even for world-readable files.
    std::thread::sleep(std::time::Duration::from_millis(100));
    fs::write(dir.join("batch-ready"), b"1").is_ok()
}

/// Poll until every job has a result and the guest consumed the whole
/// batch (job files gone). We do NOT stop on batch-done alone: the guest
/// touches it after its glob loop, which can finish with job files still
/// present if 9p showed a stale empty directory — stopping then would
/// strand those jobs. Returns true when all results are present.
fn wait_for_results(dir: &Path, names: &[String], timeout_secs: u64) -> bool {
    let job = dir.join("job");
    let out = dir.join("out");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);
    while names.iter().any(|name| {
        job.join(format!("{name}.bin")).exists() || !out.join(format!("{name}.out")).is_file()
    }) {
        if std::time::Instant::now() > deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    true
}

fn job_has_files(job: &Path) -> bool {
    fs::read_dir(job)
        .map(|it| it.flatten().next().is_some())
        .unwrap_or(false)
}

fn clear_dir(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let _ = fs::remove_file(e.path());
        }
    }
}

/// Remove stale job sidecars left by a previous batch or crashed guest.
fn clear_sidecars(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let path = e.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with(".maps")
                || name.ends_with(".progtype")
                || name.ends_with(".flags")
                || name.ends_with(".testrun")
            {
                let _ = fs::remove_file(path);
            }
        }
    }
}

/// Write one share file and make it world-readable/writable: security_model=none
/// can surface host files to the guest with ownership it cannot open.
fn write_job_file(path: &Path, data: &[u8]) -> bool {
    if fs::write(path, data).is_err() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o666));
    }
    true
}

/// Read `out/<name>.log` when requested, then always remove it so a
/// stale log cannot be mistaken for the next job's.
fn take_log(out: &Path, name: &str, want_log: bool) -> Option<String> {
    let path = out.join(format!("{name}.log"));
    let log = if want_log {
        fs::read_to_string(&path).ok()
    } else {
        None
    };
    let _ = fs::remove_file(&path);
    log
}

fn fail_all(pending: &mut Vec<QueuedJob>, why: &str, out: &Path) {
    for queued in pending.drain(..) {
        eprintln!("qemu: {why} for {}", queued.name);
        let log = take_log(out, &queued.name, queued.want_log);
        let _ = queued.resp.send(QemuAskResult::skipped(why, log));
    }
}

/// Parse one agent output file: `ACCEPT` or
/// `REJECT <reason> insn_idx=<n> errno=<n>`.
/// Infrastructure failures (the agent could not read the job file, the
/// guest verifier hit the per-program timeout, or the load failed
/// without a verifier-log line) return `None` — they are not kernel
/// verdicts and must surface as `Skipped`, never as findings (a
/// cannot-read race with the batch deadline clearing the job dir used
/// to classify as REJECT(Other) → precision-candidate).
pub fn parse_agent_verdict(text: &str) -> Option<(SideVerdict, Option<String>, Option<u32>)> {
    let first = text.lines().find(|l| !l.trim().is_empty())?;
    if first.trim() == "ACCEPT" {
        return Some((SideVerdict::Accept, None, None));
    }
    let rest = first.trim();
    if rest.trim() == "AGENT-TIMEOUT" {
        // the guest kernel verifier exceeded the per-program budget
        // (pathological program) — not a verdict
        return None;
    }
    if let Some(reason) = rest.strip_prefix("REJECT ") {
        // infrastructure failures: not kernel verdicts
        if reason.starts_with("cannot-read")
            || reason.starts_with("invalid-program")
            || reason.starts_with("no-error-line")
            || reason.starts_with("not-privileged")
            || reason.starts_with("invalid-flags")
            || reason.starts_with("unsupported-flag")
        {
            return None;
        }
        // strip the trailing "errno=<n>"
        let reason = reason
            .rsplit_once(" errno=")
            .map(|(r, _)| r)
            .unwrap_or(reason);
        let (reason, insn_idx) = match reason.rsplit_once(" insn_idx=") {
            Some((message, index)) => match index.parse::<u32>() {
                Ok(index) => (message, Some(index)),
                Err(_) => (reason, None),
            },
            None => (reason, None),
        };
        let category = categorize_reason(reason);
        return Some((
            SideVerdict::Reject { category },
            Some(reason.to_string()),
            insn_idx,
        ));
    }
    None
}

/// Parse the optional second stdout line `TESTRUN {json}` from an agent
/// output file. The first non-empty line is the verdict; only the second
/// non-empty line is examined. A missing line or malformed JSON returns
/// `None` (the malformed line is ignored).
pub fn parse_testrun_line(text: &str) -> Option<serde_json::Value> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let _verdict = lines.next()?;
    let second = lines.next()?;
    let json = second.trim().strip_prefix("TESTRUN ")?;
    serde_json::from_str(json.trim()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_verdicts() {
        assert_eq!(
            parse_agent_verdict("ACCEPT\n"),
            Some((SideVerdict::Accept, None, None))
        );
        let (v, m, idx) =
            parse_agent_verdict("REJECT invalid stack off=-520 size=8 errno=13\n").unwrap();
        assert!(matches!(v, SideVerdict::Reject { .. }));
        assert!(m.unwrap().contains("invalid stack off"));
        assert_eq!(idx, None);
        let (_, m, idx) =
            parse_agent_verdict("REJECT invalid mem access insn_idx=7 errno=13\n").unwrap();
        assert_eq!(m.as_deref(), Some("invalid mem access"));
        assert_eq!(idx, Some(7));
        assert!(parse_agent_verdict("").is_none());
        assert!(parse_agent_verdict("TIMEOUT\n").is_none());
    }

    #[test]
    fn parse_infra_failures_are_none() {
        // infrastructure failures are not kernel verdicts: they must
        // surface as Skipped, never as findings
        assert!(parse_agent_verdict("AGENT-TIMEOUT\n").is_none());
        assert!(parse_agent_verdict("REJECT cannot-read job file errno=2\n").is_none());
        assert!(parse_agent_verdict("REJECT invalid-program bytes errno=22\n").is_none());
        assert!(parse_agent_verdict("REJECT no-error-line errno=28\n").is_none());
        assert!(parse_agent_verdict("REJECT not-privileged errno=1\n").is_none());
        assert!(parse_agent_verdict("REJECT invalid-flags bad flag errno=22\n").is_none());
        assert!(parse_agent_verdict("REJECT unsupported-flag token errno=95\n").is_none());
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    fn temp_share(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rv-qemu-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn write_batch_creates_jobs_manifest_and_ready_marker() {
        let dir = temp_share("write");
        let jobs = vec![
            (
                "a".to_string(),
                vec![0xb7, 0, 0, 0, 1, 0, 0, 0],
                QemuJobMeta::default(),
            ),
            (
                "b".to_string(),
                vec![0x95, 0, 0, 0, 0, 0, 0, 0],
                QemuJobMeta::default(),
            ),
        ];
        assert!(write_batch(&dir, false, &jobs, true));
        assert!(dir.join("job/a.bin").is_file());
        assert!(dir.join("job/b.bin").is_file());
        assert_eq!(
            std::fs::read_to_string(dir.join("manifest")).unwrap(),
            "a\nb\n"
        );
        assert!(dir.join("batch-ready").is_file());
        assert!(!dir.join("strict").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_batch_stages_sidecars_and_clears_stale_ones() {
        let dir = temp_share("sidecars");
        std::fs::create_dir_all(dir.join("job")).unwrap();
        std::fs::write(dir.join("job/b.bin.maps"), "stale").unwrap();
        std::fs::write(dir.join("job/stale.bin.maps"), "stale").unwrap();
        std::fs::write(dir.join("job/stale.bin.testrun"), "stale").unwrap();
        let meta = QemuJobMeta {
            maps: Some(br#"{"1":{"map_type":"array"}}"#.to_vec()),
            prog_type: Some("socket_filter".into()),
            prog_flags: Some("kprobe".into()),
            testrun: Some(br#"{"data_hex":"00","ctx_hex":"","repeat":1}"#.to_vec()),
        };
        let jobs = vec![
            (
                "a".to_string(),
                vec![0x95, 0, 0, 0, 0, 0, 0, 0],
                meta.clone(),
            ),
            (
                "b".to_string(),
                vec![0x95, 0, 0, 0, 0, 0, 0, 0],
                QemuJobMeta::default(),
            ),
        ];
        assert!(write_batch(&dir, false, &jobs, true));
        assert_eq!(
            std::fs::read(dir.join("job/a.bin.maps")).unwrap(),
            meta.maps.clone().unwrap()
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("job/a.bin.progtype")).unwrap(),
            "socket_filter"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("job/a.bin.flags")).unwrap(),
            "kprobe"
        );
        assert_eq!(
            std::fs::read(dir.join("job/a.bin.testrun")).unwrap(),
            meta.testrun.clone().unwrap()
        );
        assert!(!dir.join("job/b.bin.maps").exists());
        assert!(!dir.join("job/b.bin.testrun").exists());
        assert!(!dir.join("job/stale.bin.maps").exists());
        assert!(!dir.join("job/stale.bin.testrun").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for file in [
                "job/a.bin",
                "job/a.bin.maps",
                "job/a.bin.progtype",
                "job/a.bin.flags",
                "job/a.bin.testrun",
            ] {
                let mode = std::fs::metadata(dir.join(file))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o666, "{file}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wait_for_results_requires_every_out_file() {
        let dir = temp_share("wait");
        let jobs = vec![(
            "a".to_string(),
            vec![0x95, 0, 0, 0, 0, 0, 0, 0],
            QemuJobMeta::default(),
        )];
        assert!(write_batch(&dir, true, &jobs, true));
        assert!(!wait_for_results(&dir, &["a".to_string()], 0));
        std::fs::write(dir.join("out/a.out"), "ACCEPT\n").unwrap();
        // the guest removes the job file after running it; the wait only
        // completes when both the verdict exists and the job is consumed
        std::fs::remove_file(dir.join("job/a.bin")).unwrap();
        assert!(wait_for_results(&dir, &["a".to_string()], 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_script_exports_log_dir_chmods_and_cleans_sidecars() {
        assert!(QEMU_RUN_SCRIPT.contains("export AGENT_LOG_DIR=/mnt/host/out"));
        assert!(QEMU_RUN_SCRIPT.contains(
            "chmod 666 \"$f\" \"$f.maps\" \"$f.progtype\" \"$f.flags\" \"$f.testrun\" 2>/dev/null"
        ));
        assert!(
            QEMU_RUN_SCRIPT
                .contains("rm -f \"$f\" \"$f.maps\" \"$f.progtype\" \"$f.flags\" \"$f.testrun\"")
        );
        assert!(QEMU_RUN_SCRIPT.contains("timeout 30 /sbin/agent \"$f\" $STRICT"));
    }

    #[test]
    fn take_log_reads_or_discards_and_removes_log_file() {
        let dir = temp_share("log");
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("a.log"), "full verifier log\n").unwrap();
        assert_eq!(
            take_log(&out, "a", true).as_deref(),
            Some("full verifier log\n")
        );
        assert!(!out.join("a.log").exists());
        std::fs::write(out.join("b.log"), "discarded\n").unwrap();
        assert_eq!(take_log(&out, "b", false), None);
        assert!(!out.join("b.log").exists());
        assert_eq!(take_log(&out, "missing", true), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ask_batch_queues_all_jobs_and_returns_input_order() {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let mut queued = Vec::new();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while queued.len() < 3 {
                let wait = deadline.saturating_duration_since(std::time::Instant::now());
                match rx.recv_timeout(wait) {
                    Ok(QemuRequest::Job(job)) => queued.push(job),
                    Ok(QemuRequest::Flush(resp)) => {
                        let _ = resp.send(());
                    }
                    Err(_) => panic!("ask_batch waited for a result before queuing all jobs"),
                }
            }
            for job in queued.into_iter().rev() {
                let message = format!(
                    "{}:{}:{}",
                    job.name,
                    job.meta.prog_type.as_deref().unwrap_or("-"),
                    job.want_log
                );
                let _ = job.resp.send(QemuAskResult {
                    verdict: SideVerdict::Accept,
                    message: Some(message),
                    insn_idx: None,
                    log: job.meta.prog_flags.clone(),
                    testrun: job
                        .meta
                        .testrun
                        .as_ref()
                        .map(|_| serde_json::json!({"retval": 7})),
                });
            }
            while let Ok(request) = rx.recv() {
                if let QemuRequest::Flush(resp) = request {
                    let _ = resp.send(());
                }
            }
        });
        let mut qemu = QemuBatch {
            tx,
            handle: Some(handle),
            retries: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };
        let meta = |ty: &str| QemuJobMeta {
            prog_type: Some(ty.into()),
            ..QemuJobMeta::default()
        };
        let mut third = meta("kprobe");
        third.prog_flags = Some("flag-c".into());
        third.testrun = Some(b"{}".to_vec());
        let jobs = vec![
            ("a".to_string(), vec![1, 2, 3], meta("socket_filter")),
            ("b".to_string(), vec![4, 5, 6], QemuJobMeta::default()),
            ("c".to_string(), vec![7, 8, 9], third),
        ];
        let results = qemu.ask_batch(&jobs, true).unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].message.as_deref(), Some("a:socket_filter:true"));
        assert_eq!(results[1].message.as_deref(), Some("b:-:true"));
        assert_eq!(results[2].message.as_deref(), Some("c:kprobe:true"));
        assert_eq!(results[2].log.as_deref(), Some("flag-c"));
        assert!(results[0].log.is_none());
        assert!(results[0].testrun.is_none());
        assert_eq!(results[2].testrun, Some(serde_json::json!({"retval": 7})));
        qemu.flush().unwrap();
    }

    #[test]
    fn parse_testrun_line_reads_second_line_and_ignores_malformed() {
        let text = "ACCEPT\nTESTRUN {\"retval\":0,\"data_out_hex\":\"\",\"ctx_out_hex\":null,\"duration\":3}\nAGENT_LOG: tail\n";
        let value = parse_testrun_line(text).expect("TESTRUN line parses");
        assert_eq!(value["retval"], 0);
        assert_eq!(value["data_out_hex"], "");
        assert!(value["ctx_out_hex"].is_null());
        assert_eq!(value["duration"], 3);
        assert!(parse_testrun_line("ACCEPT\n").is_none());
        assert!(parse_testrun_line("ACCEPT\nTESTRUN {bad}\n").is_none());
        assert!(parse_testrun_line("ACCEPT\nAGENT_LOG: x\nTESTRUN {}\n").is_none());
        assert!(parse_testrun_line("REJECT nope\nTESTRUN {\"retval\":1}\n").is_some());
        assert!(parse_testrun_line("ACCEPT\n\nTESTRUN {\"retval\":1}\n").is_some());
        assert_eq!(
            parse_agent_verdict("ACCEPT\nTESTRUN {\"retval\":0}\n"),
            Some((SideVerdict::Accept, None, None))
        );
    }
}
