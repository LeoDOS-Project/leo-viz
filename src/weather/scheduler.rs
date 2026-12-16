//! Request a pair of adjacent solver states. The renderer, wind and reports
//! all interpolate the same pair at the current Clock time.
use super::atmosphere::{Field, Timeline};
use eframe::egui;

#[cfg(not(target_arch = "wasm32"))]
use std::{collections::VecDeque, sync::mpsc};

#[cfg(not(target_arch = "wasm32"))]
struct Worker {
    request: mpsc::Sender<i64>,
    results: mpsc::Receiver<(i64, [Field; 2])>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Worker {
    fn start(ctx: egui::Context) -> Self {
        let (request, requests) = mpsc::channel::<i64>();
        let (publish, results) = mpsc::channel();
        std::thread::Builder::new()
            .name("weather".into())
            .spawn(move || {
                let mut timeline = Timeline::default();
                let mut previous = None;
                while let Ok(mut target) = requests.recv() {
                    // Coalesce scrubbing and interrupt long seeks between solver steps.
                    'request: loop {
                        let reverse = previous.is_some_and(|p| target < p);
                        // At one simulated day per second, a step lasts just 21 ms.
                        // Buffer 125 ms of playback across the more expensive
                        // six-hour forcing updates. A new request interrupts this loop.
                        for offset in 0..=6 {
                            let step = if reverse {
                                target - offset
                            } else {
                                target + offset
                            };
                            loop {
                                match requests.try_recv() {
                                    Ok(t) => {
                                        target = requests.try_iter().last().unwrap_or(t);
                                        continue 'request;
                                    }
                                    Err(mpsc::TryRecvError::Disconnected) => return,
                                    Err(mpsc::TryRecvError::Empty) => (),
                                }
                                if let Some(fields) = timeline.poll_pair(step, 4) {
                                    if publish.send((step, fields)).is_err() {
                                        return;
                                    }
                                    if offset == 0 {
                                        previous = Some(target);
                                        ctx.request_repaint();
                                    }
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }
            })
            .expect("start atmospheric solver");
        Self { request, results }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(super) struct Scheduler {
    worker: Option<Worker>,
    requested: Option<i64>,
    ready: VecDeque<(i64, [Field; 2])>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Scheduler {
    pub fn fields(&mut self, ctx: &egui::Context, step: i64) -> Option<[Field; 2]> {
        let worker = self
            .worker
            .get_or_insert_with(|| Worker::start(ctx.clone()));
        for (t, pair) in worker.results.try_iter() {
            self.ready.retain(|(s, _)| *s != t);
            if self.ready.len() >= 8 {
                self.ready.pop_front();
            }
            self.ready.push_back((t, pair));
        }
        if self.requested != Some(step) {
            if worker.request.send(step).is_err() {
                self.worker = None;
                self.requested = None;
                ctx.request_repaint();
                return None;
            }
            self.requested = Some(step);
        }
        self.ready
            .iter()
            .find(|(t, _)| *t == step)
            .map(|(_, pair)| pair.clone())
    }
}

// The browser build has no shared-memory threads. Limit work per UI pass,
// including when more than one view asks for the same fields.
#[cfg(target_arch = "wasm32")]
#[derive(Default)]
pub(super) struct Scheduler {
    timeline: Timeline,
    last_pass: Option<u64>,
}

#[cfg(target_arch = "wasm32")]
impl Scheduler {
    pub fn fields(&mut self, ctx: &egui::Context, step: i64) -> Option<[Field; 2]> {
        let pass = ctx.cumulative_pass_nr();
        let budget = usize::from(self.last_pass.replace(pass) != Some(pass));
        let pair = self.timeline.poll_pair(step, budget);
        if pair.is_none() {
            ctx.request_repaint();
        }
        pair
    }
}
