//! The assembled-system dump behind `PPF_DUMP_MG_ON_BREAKDOWN`: it writes the
//! assembled Newton system `M x = b`, with `M = A_dyn + B_fixed + C_diag`
//! stored as the upper-triangle off-diagonal COO plus one 3x3 block per row,
//! to `$PPF_DUMP_DIR/linsys_<tag>.bin`, for the multigrid breakdown dump
//! (`multigrid::dump_on_breakdown`) to replay. The file
//! layout is the one this module writes below, and nothing else reads it. The
//! COO pass runs on the device through the `dump_linsys_row_to_coo` entry
//! (`src/kernels/main/dump_linsys.kernel.cpp`); this file is its host half.
//! `unresolved.rs` reads the same matrix to judge a truncated solve.
use std::io::Write;

use ppf_cts_compute::{AllocLabel, Device, Handle, ReadbackBuffer};

use super::kernels::DumpLinsysRowToCooArgs;
use super::operator::Operator;
use super::scene::FatalResult;

const MAGIC: u32 = 0x4C53_5953;

/// The assembled matrix on the host: the blocks above the diagonal, column
/// major, the contact matrix's first, and one diagonal block a row.
pub struct Assembled {
    pub rows: Vec<u32>,
    pub columns: Vec<u32>,
    pub blocks: Vec<f32>,
    pub diagonal: Vec<f32>,
    /// How many of the records are the contact matrix's.
    pub contact_records: usize,
    /// `C` alone, and `C` with the contact matrix's diagonal blocks.
    pub block_diagonal: Vec<f32>,
    pub contact_diagonal: Vec<f32>,
}

/// Read the assembled matrix back. Ties are left out: this is `A + B + C`.
pub fn read<D: Device>(
    device: &mut D,
    operator: &Operator,
    vertices: usize,
) -> FatalResult<Assembled> {
    let n = vertices;
    let fixed_nnz = operator.fixed.value.size as usize / 9;
    let dyn_nnz = operator
        .dynamic
        .as_ref()
        .map(|d| d.value.size as usize / 9)
        .unwrap_or(0);
    // Upper-bound the off-diagonal COO by the total stored nnz of both CSRs.
    // Every entry the passes emit comes from a stored block of one of the two,
    // so the bound cannot be exceeded, and `.max(1)` keeps the allocation legal
    // when both are empty.
    let capacity = (fixed_nnz + dyn_nnz).max(1);

    let mut cursor = ReadbackBuffer::<u32>::default();
    cursor.size(device, 1, AllocLabel("dump_linsys.cursor"))?;
    cursor.seed(device, &[0u32])?;
    let mut out_row = ReadbackBuffer::<u32>::default();
    out_row.size(device, capacity, AllocLabel("dump_linsys.row"))?;
    let mut out_column = ReadbackBuffer::<u32>::default();
    out_column.size(device, capacity, AllocLabel("dump_linsys.column"))?;
    let mut out_block = ReadbackBuffer::<f32>::default();
    out_block.size(device, 9 * capacity, AllocLabel("dump_linsys.block"))?;
    // The diagonal opens as C, and the two passes add each CSR's own diagonal
    // blocks into it, so what is written out is the full diagonal of `M`.
    let mut diagonal = ReadbackBuffer::<f32>::default();
    diagonal.size(device, 9 * n, AllocLabel("dump_linsys.diagonal"))?;
    device.copy(diagonal.handle(), 0, operator.diagonal, 0, 36 * n)?;

    // A CSR offset array has n + 1 entries; the entry reads `row_begin[row]`
    // and `row_end[row]`, so the second view is the same array one element on.
    let one_on = |offset: Handle| Handle {
        arena: offset.arena,
        off: offset.off + 4,
        size: n as u32,
        allocated: n as u32,
    };
    // The handles are taken per call rather than captured, because the split
    // below reads two of these buffers back between the two passes.
    let pass = |device: &mut D,
                    offset: Handle,
                    index: Handle,
                    value: Handle,
                    cursor: Handle,
                    out: [Handle; 3],
                    diagonal: Handle|
     -> FatalResult<()> {
        let args = DumpLinsysRowToCooArgs {
            row_begin: offset,
            row_end: one_on(offset),
            column: index,
            block: value,
            cursor,
            out_row: out[0],
            out_column: out[1],
            out_block: out[2],
            diagonal,
            capacity: capacity as u32,
            count: n as u32,
            seam_arena_count: 0,
        };
        // SAFETY: every handle names a live allocation sized for `n` rows or
        // `capacity` entries, which is what the entry's bounds are declared over.
        unsafe { device.launch("step.dump_linsys", &args, n as u32) }?;
        Ok(())
    };
    // THE CONTACT MATRIX'S OWN SHARE, read between the two passes. The cursor
    // after the dynamic pass counts its records, which are therefore the
    // leading ones of the file, and the diagonal at that point is `C` plus the
    // contact matrix's diagonal blocks. A preconditioner study needs the three
    // terms apart, and the file's own layout sums them.
    let block_diagonal: Vec<f32> = {
        diagonal.download(device)?;
        diagonal.host()[..9 * n].to_vec()
    };
    if let Some(dynamic) = operator.dynamic.as_ref() {
        let out = [out_row.handle(), out_column.handle(), out_block.handle()];
        pass(device, dynamic.offset, dynamic.index, dynamic.value, cursor.handle(), out, diagonal.handle())?;
    }
    cursor.download(device)?;
    let dynamic_records = (cursor.host()[0] as usize).min(capacity);
    let contact_diagonal: Vec<f32> = {
        diagonal.download(device)?;
        diagonal.host()[..9 * n].to_vec()
    };
    {
        let out = [out_row.handle(), out_column.handle(), out_block.handle()];
        pass(
            device,
            operator.fixed.offset,
            operator.fixed.index,
            operator.fixed.value,
            cursor.handle(),
            out,
            diagonal.handle(),
        )?;
    }

    cursor.download(device)?;
    out_row.download(device)?;
    out_column.download(device)?;
    out_block.download(device)?;
    diagonal.download(device)?;
    let records = (cursor.host()[0] as usize).min(capacity);
    Ok(Assembled {
        rows: out_row.host()[..records].to_vec(),
        columns: out_column.host()[..records].to_vec(),
        blocks: out_block.host()[..9 * records].to_vec(),
        diagonal: diagonal.host()[..9 * n].to_vec(),
        contact_records: dynamic_records,
        block_diagonal,
        contact_diagonal,
    })
}

/// Write the assembled system to `$PPF_DUMP_DIR/{linsys,evalx,split}_<tag>.bin`.
pub fn write_tagged<D: Device>(
    device: &mut D,
    operator: &Operator,
    force: Handle,
    eval_x: Handle,
    vertices: usize,
    tag: &str,
) -> FatalResult<()> {
    let n = vertices;
    let assembled = read(device, operator, vertices)?;
    let n_off = assembled.rows.len();
    let mut rhs = ReadbackBuffer::<f32>::default();
    rhs.size(device, 3 * n, AllocLabel("dump_linsys.rhs"))?;
    device.copy(rhs.handle(), 0, force, 0, 12 * n)?;
    // THE ITERATE TOO, as raw int32 words, so two builds' iterates can be
    // compared bit for bit. It goes to its own `evalx_<tag>.bin` below, leaving
    // the `linsys_<tag>.bin` layout exactly as the module doc states it.
    let mut iterate = ReadbackBuffer::<i32>::default();
    iterate.size(device, 3 * n, AllocLabel("dump_linsys.iterate"))?;
    device.copy(iterate.handle(), 0, eval_x, 0, 12 * n)?;

    rhs.download(device)?;
    iterate.download(device)?;

    let dir = crate::env_options::dump_dir();
    let path = format!("{dir}/linsys_{tag}.bin");
    let file = ppf_cts_disk::File::create(&path)
        .unwrap_or_else(|e| panic!("dump_linsys: cannot open {path}: {e}"));
    let mut w = std::io::BufWriter::new(file);
    let put_u32 = |w: &mut std::io::BufWriter<std::fs::File>, v: u32| w.write_all(&v.to_le_bytes()).expect("write");
    let put_f32s = |w: &mut std::io::BufWriter<std::fs::File>, v: &[f32]| {
        for x in v {
            w.write_all(&x.to_le_bytes()).expect("write");
        }
    };
    put_u32(&mut w, MAGIC);
    put_u32(&mut w, n as u32);
    put_u32(&mut w, n_off as u32);
    let (rows, cols, blocks) = (&assembled.rows, &assembled.columns, &assembled.blocks);
    for k in 0..n_off {
        put_u32(&mut w, rows[k]);
        put_u32(&mut w, cols[k]);
        put_f32s(&mut w, &blocks[9 * k..9 * k + 9]);
    }
    put_f32s(&mut w, &assembled.diagonal);
    put_f32s(&mut w, &rhs.host()[..3 * n]);
    w.flush().expect("flush");
    let xpath = format!("{dir}/evalx_{tag}.bin");
    let mut xw = std::io::BufWriter::new(ppf_cts_disk::File::create(&xpath).expect("create evalx"));
    for v in &iterate.host()[..3 * n] {
        xw.write_all(&v.to_le_bytes()).expect("write");
    }
    xw.flush().expect("flush");
    // The split: how many leading records are the contact matrix's, the block
    // diagonal `C` alone, and `C` plus the contact matrix's diagonal blocks.
    let spath = format!("{dir}/split_{tag}.bin");
    let mut sw = std::io::BufWriter::new(ppf_cts_disk::File::create(&spath).expect("create split"));
    put_u32(&mut sw, assembled.contact_records as u32);
    put_f32s(&mut sw, &assembled.block_diagonal);
    put_f32s(&mut sw, &assembled.contact_diagonal);
    sw.flush().expect("flush");
    eprintln!("[dump_linsys] wrote {path}: nrow={n} n_offdiag={n_off} (tag {tag})");
    Ok(())
}
