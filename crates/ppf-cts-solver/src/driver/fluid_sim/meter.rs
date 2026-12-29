// File: fluid_sim/meter.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! The build's own device, counting what a step asks of it, and timing it by
//! region on request. A library backend opens once a process, so on one these
//! tests run with `--test-threads=1`, and no test may hold two devices.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use ppf_cts_compute::{
    AllocLabel, Counters, Device, DeviceInfo, Diag, Encoder, Fault, Handle, KernelDecl, KernelId,
};

use crate::driver::launch::{backend, Backend};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub submissions: u64,
    pub reads: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub allocations: u64,
}

thread_local! {
    static HELD: Cell<bool> = const { Cell::new(false) };
}

/// The one device a test may hold at a time. A test is a thread, so tests that run
/// side by side do not meet here.
struct Only;

impl Only {
    fn claim() -> Only {
        assert!(
            !HELD.replace(true),
            "this test holds a device already, and only the CPU build can open a second: \
             drop the first one, with the world it is in, before the next starts"
        );
        Only
    }
}

impl Drop for Only {
    fn drop(&mut self) {
        HELD.set(false);
    }
}

pub struct Meter {
    inner: Backend,
    pub tally: Tally,
    /// Seconds by region, each submission waited for. `None` leaves the device
    /// to run as it does in a solve.
    pub seconds: Option<BTreeMap<&'static str, f64>>,
    /// Last, so that the device has closed when another may open.
    _only: Only,
}

impl Meter {
    pub fn new() -> Meter {
        let only = Only::claim();
        Meter { inner: backend(), tally: Tally::default(), seconds: None, _only: only }
    }

    fn timed<T>(
        &mut self, region: &'static str, work: impl FnOnce(&mut Backend) -> Result<T, Fault>,
    ) -> Result<T, Fault> {
        if self.seconds.is_none() {
            return work(&mut self.inner);
        }
        let start = Instant::now();
        let out = work(&mut self.inner)?;
        self.inner.wait()?;
        *self.seconds.as_mut().unwrap().entry(region).or_default() += start.elapsed().as_secs_f64();
        Ok(out)
    }
}

impl Device for Meter {
    type Region = (&'static str, <Backend as Device>::Region);

    fn info(&self) -> &DeviceInfo {
        self.inner.info()
    }
    fn kernels(&self) -> &'static [KernelDecl] {
        self.inner.kernels()
    }
    fn missing(&self) -> &[KernelId] {
        self.inner.missing()
    }
    fn prepare_kernels(&mut self, ids: &[KernelId]) -> Result<(), Fault> {
        self.inner.prepare_kernels(ids)
    }
    fn alloc(
        &mut self, count: usize, elem_size: usize, align: usize, label: AllocLabel,
    ) -> Result<Handle, Fault> {
        self.tally.allocations += 1;
        self.timed("allocate", |d| d.alloc(count, elem_size, align, label))
    }
    fn grow(
        &mut self, handle: &mut Handle, new_count: usize, elem_size: usize, align: usize,
    ) -> Result<(), Fault> {
        self.tally.allocations += 1;
        self.timed("allocate", |d| d.grow(handle, new_count, elem_size, align))
    }
    fn free(&mut self, handle: &mut Handle) -> Result<(), Fault> {
        self.inner.free(handle)
    }
    fn write(&mut self, handle: Handle, byte_offset: usize, src: &[u8]) -> Result<(), Fault> {
        self.tally.bytes_written += src.len() as u64;
        self.timed("write", |d| d.write(handle, byte_offset, src))
    }
    fn read(&mut self, handle: Handle, byte_offset: usize, dst: &mut [u8]) -> Result<(), Fault> {
        self.tally.reads += 1;
        self.tally.bytes_read += dst.len() as u64;
        self.timed("read", |d| d.read(handle, byte_offset, dst))
    }
    fn copy(
        &mut self, dst: Handle, dst_byte_offset: usize, src: Handle, src_byte_offset: usize,
        bytes: usize,
    ) -> Result<(), Fault> {
        self.tally.submissions += 1;
        self.timed("copy", |d| d.copy(dst, dst_byte_offset, src, src_byte_offset, bytes))
    }
    fn fill_zero(&mut self, handle: Handle, bytes: usize) -> Result<(), Fault> {
        self.tally.submissions += 1;
        self.timed("fill", |d| d.fill_zero(handle, bytes))
    }
    fn allocator_generation(&self) -> u64 {
        self.inner.allocator_generation()
    }
    fn bytes_reserved(&self) -> u64 {
        self.inner.bytes_reserved()
    }
    fn run<F>(&mut self, region: &'static str, body: F) -> Result<Diag, Fault>
    where
        F: FnOnce(&mut dyn Encoder) -> Result<(), Fault>,
    {
        self.tally.submissions += 1;
        self.timed(region, |d| d.run(region, body))
    }
    fn wait(&mut self) -> Result<(), Fault> {
        self.inner.wait()
    }
    fn take_late_failure(&mut self) -> Option<Fault> {
        self.inner.take_late_failure()
    }
    fn record<F>(&mut self, region: &'static str, body: F) -> Result<Self::Region, Fault>
    where
        F: FnOnce(&mut dyn Encoder) -> Result<(), Fault>,
    {
        self.timed("record", |d| d.record(region, body)).map(|r| (region, r))
    }
    fn replay(&mut self, region: &Self::Region, repeats: u32) -> Result<Diag, Fault> {
        self.tally.submissions += 1;
        self.timed(region.0, |d| d.replay(&region.1, repeats))
    }
    fn release(&mut self, region: Self::Region) {
        self.inner.release(region.1)
    }
    fn counters(&self) -> Counters {
        self.inner.counters()
    }
    fn counters_reset(&mut self) {
        self.inner.counters_reset()
    }
}
