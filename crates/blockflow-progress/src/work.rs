//! Progress for jobs that schedule work without a block grid.
//! Snapshots replace previous values, so dropped samples do not lose counts.
use super::{Heartbeat, Level, Outcome, Record, StreamWriter, Trailer, SCHEMA, VERSION};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// A single registered worker at sampling time. CPU capacity describes the
/// worker's view of the host and must not be summed across colocated workers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkerSnapshot {
    pub id: String,
    pub host: String,
    pub cpus: Option<u64>,
    pub leased: u64,
    pub completed: u64,
    pub failed_attempts: u64,
    pub since_contact_ms: u64,
}

/// One stage's current counters. A changing queue is not an estimate of total work.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkSnapshot {
    pub stage: String,
    pub unit: String,
    pub completed: u64,
    pub total: Option<u64>,
    pub pending: u64,
    /// Submitted to an executor, including work queued there.
    pub dispatched: u64,
    pub failed: u64,
    pub cached: u64,
    pub reissued: u64,
    pub workers_live: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub workers: Vec<WorkerSnapshot>,
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Single writer owned by the job coordinator. Each update is a heartbeat,
/// independent of the detail-event budget.
pub struct WorkWriter {
    stream: StreamWriter,
    start: Instant,
    seq: u64,
}

impl WorkWriter {
    pub fn create(path: impl AsRef<Path>, run: &str) -> io::Result<Self> {
        let stream = StreamWriter::create(
            path,
            json!({
                "type":"run_started","schema":SCHEMA,"version":VERSION,
                "level":Level::Summary,"run":run,"t_unix_ms":unix_ms(),
                "strategy":"work","volume":[0,0,0],"tasks":0,"phases":[]
            }),
        )?;
        Ok(Self {
            stream,
            start: Instant::now(),
            seq: 0,
        })
    }

    pub fn update(&mut self, work: WorkSnapshot) -> io::Result<()> {
        self.seq += 1;
        self.stream.write_record(&Record::Heartbeat(Heartbeat {
            t_unix_ms: unix_ms(),
            elapsed_ms: self.start.elapsed().as_millis() as u64,
            seq: self.seq,
            phase: None,
            admitted: vec![],
            done: vec![],
            events_written: 0,
            events_dropped: 0,
            io_faulted: false,
            work: Some(work),
        }))
    }

    pub fn finish(mut self, outcome: Outcome, message: Option<String>) -> io::Result<()> {
        self.stream.write_record(&Record::Trailer(Trailer {
            t_unix_ms: unix_ms(),
            elapsed_ms: self.start.elapsed().as_millis() as u64,
            outcome,
            message,
            tasks: 0,
            done: vec![],
            events: 0,
            listener_faults: 0,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fold, Tail};

    #[test]
    fn new_evidence_does_not_turn_a_drained_queue_into_a_percentage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("progress.jsonl");
        let mut writer = WorkWriter::create(&path, "search").unwrap();
        let mut tail = Tail::new(&path);
        let mut fold = Fold::default();
        for pending in [0, 7, 1] {
            let sample = WorkSnapshot {
                stage: "search".into(),
                completed: 5,
                pending,
                ..Default::default()
            };
            writer.update(sample.clone()).unwrap();
            for record in tail.poll().unwrap() {
                fold.feed(&record);
            }
            let p = fold.progress().unwrap();
            assert_eq!(p.work, Some(sample));
            assert_eq!((p.percent, p.eta_ms), (None, None));
            assert!(p.phases.is_empty());
        }
        writer.finish(Outcome::Ok, None).unwrap();
        for record in tail.poll().unwrap() {
            fold.feed(&record);
        }
        let p = fold.progress().unwrap();
        assert_eq!(p.outcome, Some(Outcome::Ok));
        assert_eq!(p.work.unwrap().pending, 1);
        assert!(p.percent.is_none());
    }

    #[test]
    fn known_stage_total_does_not_predict_whole_job_eta() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("progress.jsonl");
        let mut writer = WorkWriter::create(&path, "prep").unwrap();
        writer
            .update(WorkSnapshot {
                stage: "flatten".into(),
                completed: 1,
                total: Some(4),
                ..Default::default()
            })
            .unwrap();
        let mut fold = Fold::default();
        for record in Tail::new(path).poll().unwrap() {
            fold.feed(&record);
        }
        let p = fold.progress().unwrap();
        assert_eq!(p.work.unwrap().total, Some(4));
        assert_eq!((p.percent, p.eta_ms), (None, None));
    }
}
