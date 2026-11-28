//! Bounds-checked zero-allocation GGUF v2/v3 parser (`#![no_std]`).

/// Positional random-read trait allowing `#![no_std]` inspection over memory slices,
/// UEFI block devices, or POSIX `pread` descriptors without heap allocation.
pub trait ReadAt {
    fn file_len(&self) -> u64;
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), GgufError>;
}

impl ReadAt for &[u8] {
    #[inline]
    fn file_len(&self) -> u64 {
        self.len() as u64
    }

    #[inline]
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), GgufError> {
        let start = usize::try_from(offset).map_err(|_| GgufError::OutOfBounds)?;
        let end = start.checked_add(dst.len()).ok_or(GgufError::OutOfBounds)?;
        if end > self.len() {
            return Err(GgufError::OutOfBounds);
        }
        dst.copy_from_slice(&self[start..end]);
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GgufError {
    BadMagic,
    UnsupportedVersion,
    OutOfBounds,
    MalformedHeader,
}

impl core::fmt::Display for GgufError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadMagic => f.write_str("invalid GGUF magic header"),
            Self::UnsupportedVersion => f.write_str("unsupported GGUF format version"),
            Self::OutOfBounds => f.write_str("GGUF read or slice out of bounds"),
            Self::MalformedHeader => f.write_str("malformed GGUF header metadata"),
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ4NL = 20,
    BF16 = 30,
    Unknown = 255,
}

impl GgmlType {
    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            30 => Self::BF16,
            _ => Self::Unknown,
        }
    }

    /// `(block_elements, block_bytes)` for standard GGML types.
    #[inline]
    pub const fn block_layout(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::IQ4NL => (32, 18),
            Self::Unknown => (1, 0),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct GgufModelSummary {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub alignment: u64,
    pub data_offset: u64,
    pub arch_len: usize,
    pub arch: [u8; 48],
    pub block_count: u32,
    pub embedding_length: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub vocab_size: u32,
    pub total_tensor_bytes: u64,
    pub total_tensors_scanned: u64,
    pub ffn_gate_exps_bytes: u64,
    pub first_exps_offset: u64,
    pub first_exps_bytes: u64,
}

impl Default for GgufModelSummary {
    fn default() -> Self {
        Self {
            version: 0,
            tensor_count: 0,
            kv_count: 0,
            alignment: 0,
            data_offset: 0,
            arch_len: 0,
            arch: [0u8; 48],
            block_count: 0,
            embedding_length: 0,
            head_count: 0,
            head_count_kv: 0,
            expert_count: 0,
            expert_used_count: 0,
            vocab_size: 0,
            total_tensor_bytes: 0,
            total_tensors_scanned: 0,
            ffn_gate_exps_bytes: 0,
            first_exps_offset: 0,
            first_exps_bytes: 0,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct GgufTensorMeta {
    pub name_len: usize,
    pub name: [u8; 96],
    pub n_dims: u32,
    pub ne: [u64; 4],
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub byte_len: u64,
}

struct Cursor<'a, R: ReadAt + ?Sized> {
    r: &'a R,
    pos: u64,
    end: u64,
}

impl<'a, R: ReadAt + ?Sized> Cursor<'a, R> {
    #[inline]
    fn rd_bytes(&mut self, dst: &mut [u8]) -> Result<(), GgufError> {
        let next = self.pos.checked_add(dst.len() as u64).ok_or(GgufError::OutOfBounds)?;
        if next > self.end {
            return Err(GgufError::OutOfBounds);
        }
        self.r.read_at(self.pos, dst)?;
        self.pos = next;
        Ok(())
    }

    #[inline]
    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        let next = self.pos.checked_add(n).ok_or(GgufError::OutOfBounds)?;
        if next > self.end {
            return Err(GgufError::OutOfBounds);
        }
        self.pos = next;
        Ok(())
    }

    #[inline]
    fn rd_u32(&mut self) -> Result<u32, GgufError> {
        let mut b = [0u8; 4];
        self.rd_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    fn rd_u64(&mut self) -> Result<u64, GgufError> {
        let mut b = [0u8; 8];
        self.rd_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn rd_str_buf(&mut self, buf: &mut [u8]) -> Result<usize, GgufError> {
        let n = self.rd_u64()?;
        if self.pos.checked_add(n).is_none_or(|p| p > self.end) {
            return Err(GgufError::MalformedHeader);
        }
        let keep = (n as usize).min(buf.len());
        if keep > 0 {
            self.rd_bytes(&mut buf[..keep])?;
        }
        let rem = n - (keep as u64);
        if rem > 0 {
            self.skip(rem)?;
        }
        Ok(keep)
    }
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn rd_kv_uint<R: ReadAt + ?Sized>(cur: &mut Cursor<'_, R>, vtype: u32) -> Result<Option<u64>, GgufError> {
    match vtype {
        4 => Ok(Some(cur.rd_u32()? as u64)),
        5 => {
            let mut b = [0u8; 4];
            cur.rd_bytes(&mut b)?;
            let v = i32::from_le_bytes(b);
            Ok(Some(v.max(0) as u64))
        }
        10 => Ok(Some(cur.rd_u64()?)),
        _ => {
            skip_value(cur, vtype)?;
            Ok(None)
        }
    }
}

fn skip_value<R: ReadAt + ?Sized>(cur: &mut Cursor<'_, R>, vtype: u32) -> Result<(), GgufError> {
    if let Some(sz) = scalar_size(vtype) {
        return cur.skip(sz);
    }
    match vtype {
        8 => {
            let n = cur.rd_u64()?;
            cur.skip(n)
        }
        9 => {
            let etype = cur.rd_u32()?;
            let count = cur.rd_u64()?;
            if let Some(sz) = scalar_size(etype) {
                let tot = count.checked_mul(sz).ok_or(GgufError::MalformedHeader)?;
                cur.skip(tot)
            } else {
                for _ in 0..count {
                    skip_value(cur, etype)?;
                }
                Ok(())
            }
        }
        _ => Err(GgufError::MalformedHeader),
    }
}

fn ends_with(s: &[u8], suf: &[u8]) -> bool {
    s.len() >= suf.len() && &s[s.len() - suf.len()..] == suf
}

/// Parse GGUF metadata + scan tensor records via zero-copy `ReadAt`.
/// If `on_tensor` is provided, invokes it for every tensor header entry.
pub fn inspect_gguf<R, F>(reader: &R, mut on_tensor: Option<F>) -> Result<GgufModelSummary, GgufError>
where
    R: ReadAt + ?Sized,
    F: FnMut(&GgufTensorMeta),
{
    let file_len = reader.file_len();
    let mut cur = Cursor {
        r: reader,
        pos: 0,
        end: file_len,
    };

    let mut magic = [0u8; 4];
    cur.rd_bytes(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(GgufError::BadMagic);
    }
    let version = cur.rd_u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion);
    }
    let tensor_count = cur.rd_u64()?;
    let kv_count = cur.rd_u64()?;

    let mut sum = GgufModelSummary {
        version,
        tensor_count,
        kv_count,
        alignment: 32,
        ..Default::default()
    };

    let mut kbuf = [0u8; 96];
    let mut vbuf = [0u8; 48];
    for _ in 0..kv_count {
        let klen = cur.rd_str_buf(&mut kbuf)?;
        let key = &kbuf[..klen];
        let vtype = cur.rd_u32()?;

        if key == b"general.alignment" {
            if let Some(a) = rd_kv_uint(&mut cur, vtype)? && a > 0 && a.is_power_of_two() {
                sum.alignment = a;
            }
        } else if key == b"general.architecture" && vtype == 8 {
            sum.arch_len = cur.rd_str_buf(&mut vbuf)?;
            sum.arch[..sum.arch_len].copy_from_slice(&vbuf[..sum.arch_len]);
        } else if ends_with(key, b".block_count") {
            if let Some(v) = rd_kv_uint(&mut cur, vtype)? {
                sum.block_count = v as u32;
            }
        } else if ends_with(key, b".embedding_length") {
            if let Some(v) = rd_kv_uint(&mut cur, vtype)? {
                sum.embedding_length = v as u32;
            }
        } else if ends_with(key, b".attention.head_count") {
            if let Some(v) = rd_kv_uint(&mut cur, vtype)? {
                sum.head_count = v as u32;
            }
        } else if ends_with(key, b".attention.head_count_kv") {
            if let Some(v) = rd_kv_uint(&mut cur, vtype)? {
                sum.head_count_kv = v as u32;
            }
        } else if ends_with(key, b".expert_count") {
            if let Some(v) = rd_kv_uint(&mut cur, vtype)? {
                sum.expert_count = v as u32;
            }
        } else if ends_with(key, b".expert_used_count") {
            if let Some(v) = rd_kv_uint(&mut cur, vtype)? {
                sum.expert_used_count = v as u32;
            }
        } else if ends_with(key, b".vocab_size") || key == b"tokenizer.ggml.tokens" {
            if key == b"tokenizer.ggml.tokens" && vtype == 9 {
                let etype = cur.rd_u32()?;
                let cnt = cur.rd_u64()?;
                if sum.vocab_size == 0 {
                    sum.vocab_size = cnt as u32;
                }
                if let Some(sz) = scalar_size(etype) {
                    cur.skip(cnt.checked_mul(sz).ok_or(GgufError::MalformedHeader)?)?;
                } else {
                    for _ in 0..cnt {
                        skip_value(&mut cur, etype)?;
                    }
                }
            } else if let Some(v) = rd_kv_uint(&mut cur, vtype)? {
                sum.vocab_size = v as u32;
            }
        } else {
            skip_value(&mut cur, vtype)?;
        }
    }

    // Scan tensor descriptors (still zero heap alloc).
    let mut tmp_metas = [GgufTensorMeta {
        name_len: 0,
        name: [0; 96],
        n_dims: 0,
        ne: [1; 4],
        ggml_type: GgmlType::Unknown,
        rel_offset: 0,
        byte_len: 0,
    }; 1];
    let mut name_buf = [0u8; 96];

    let tensor_start_end_check = cur.pos;
    let _ = tensor_start_end_check;

    // First compute data_offset after reading tensors: track in two passes or accumulate max end offset.
    let mut total_bytes = 0u64;
    for t_idx in 0..tensor_count {
        let nlen = cur.rd_str_buf(&mut name_buf)?;
        let n_dims = cur.rd_u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(GgufError::MalformedHeader);
        }
        let mut ne = [1u64; 4];
        let mut elems = 1u64;
        for slot in ne.iter_mut().take(n_dims as usize) {
            let d = cur.rd_u64()?;
            elems = elems.checked_mul(d).ok_or(GgufError::MalformedHeader)?;
            *slot = d;
        }
        let raw_type = cur.rd_u32()?;
        let ggml_type = GgmlType::from_u32(raw_type);
        let rel_offset = cur.rd_u64()?;
        let (be, bb) = ggml_type.block_layout();
        let blocks = elems.div_ceil(be);
        let byte_len = blocks.saturating_mul(bb);

        total_bytes = total_bytes.saturating_add(byte_len);
        if t_idx < tensor_count {
            sum.total_tensors_scanned += 1;
        }

        let nm = &name_buf[..nlen];
        if ends_with(nm, b"ffn_gate_exps.weight") {
            sum.ffn_gate_exps_bytes = byte_len;
            if sum.first_exps_bytes == 0 {
                sum.first_exps_offset = rel_offset;
                sum.first_exps_bytes = byte_len;
            }
        }

        if let Some(cb) = on_tensor.as_mut() {
            let meta = &mut tmp_metas[0];
            meta.name_len = nlen;
            meta.name[..nlen].copy_from_slice(nm);
            meta.n_dims = n_dims;
            meta.ne = ne;
            meta.ggml_type = ggml_type;
            meta.rel_offset = rel_offset;
            meta.byte_len = byte_len;
            cb(meta);
        }
    }

    let align = sum.alignment.max(1);
    sum.data_offset = cur.pos.div_ceil(align).saturating_mul(align);
    if sum.first_exps_bytes != 0 {
        sum.first_exps_offset = sum.data_offset.saturating_add(sum.first_exps_offset);
    }
    sum.total_tensor_bytes = total_bytes;
    Ok(sum)
}
