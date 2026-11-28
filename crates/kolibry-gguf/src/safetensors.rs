//! Bounds-checked zero-allocation Safetensors JSON header scanner (`#![no_std]`).

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SafetensorsError {
    OutOfBounds,
    MalformedHeader,
}

impl core::fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfBounds => f.write_str("safetensors offset out of bounds"),
            Self::MalformedHeader => f.write_str("malformed safetensors JSON header"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorMeta {
    pub name_start: usize,
    pub name_len: usize,
    pub rank: usize,
    pub shape: [u64; 4],
    pub data_start: u64,
    pub data_end: u64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SafetensorsSummary {
    pub header_bytes: u64,
    pub data_offset: u64,
    pub tensor_count: usize,
    pub f32_tensors: usize,
    pub total_tensor_bytes: u64,
}

fn parse_u64_ascii(bytes: &[u8], i: &mut usize) -> Option<u64> {
    while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
        *i += 1;
    }
    let start = *i;
    let mut val = 0u64;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((bytes[*i] - b'0') as u64)?;
        *i += 1;
    }
    (*i > start).then_some(val)
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Inspect a Safetensors JSON header slice (`json = file[8..8+hdr_len]`) with zero heap allocation.
pub fn inspect_safetensors_header<F>(
    header_json: &[u8],
    header_len: u64,
    file_len: u64,
    mut on_tensor: Option<F>,
) -> Result<SafetensorsSummary, SafetensorsError>
where
    F: FnMut(&SafetensorsTensorMeta),
{
    let data_offset = 8u64.checked_add(header_len).ok_or(SafetensorsError::OutOfBounds)?;
    if data_offset > file_len {
        return Err(SafetensorsError::OutOfBounds);
    }

    let mut summary = SafetensorsSummary {
        header_bytes: header_len,
        data_offset,
        ..Default::default()
    };

    let n = header_json.len();
    let mut i = 0usize;
    while i < n {
        if header_json[i] != b'"' {
            i += 1;
            continue;
        }
        let name_start = i + 1;
        let mut name_end = name_start;
        while name_end < n && header_json[name_end] != b'"' {
            if header_json[name_end] == b'\\' {
                name_end += 1;
            }
            name_end += 1;
        }
        if name_end >= n {
            break;
        }
        let mut after = name_end + 1;
        while after < n && header_json[after].is_ascii_whitespace() {
            after += 1;
        }
        if after >= n || header_json[after] != b':' {
            i = name_end + 1;
            continue;
        }
        after += 1;
        while after < n && header_json[after].is_ascii_whitespace() {
            after += 1;
        }
        if after >= n || header_json[after] != b'{' {
            i = name_end + 1;
            continue;
        }
        let key = &header_json[name_start..name_end];
        let mut obj_end = after + 1;
        let mut depth = 1usize;
        while obj_end < n && depth > 0 {
            if header_json[obj_end] == b'{' {
                depth += 1;
            } else if header_json[obj_end] == b'}' {
                depth -= 1;
            }
            obj_end += 1;
        }
        if depth != 0 {
            return Err(SafetensorsError::MalformedHeader);
        }
        let obj = &header_json[after..obj_end];
        if key == b"__metadata__" {
            i = obj_end;
            continue;
        }

        let is_f32 = find_subslice(obj, b"\"F32\"").is_some();
        let Some(sh_pos) = find_subslice(obj, b"\"shape\"") else {
            return Err(SafetensorsError::MalformedHeader);
        };
        let Some(lb) = obj[sh_pos..].iter().position(|&b| b == b'[') else {
            return Err(SafetensorsError::MalformedHeader);
        };
        let mut si = sh_pos + lb + 1;
        let mut shape = [0u64; 4];
        let mut rank = 0usize;
        while si < obj.len() && obj[si] != b']' {
            if let Some(dim) = parse_u64_ascii(obj, &mut si) {
                if rank < 4 {
                    shape[rank] = dim;
                }
                rank += 1;
            }
            while si < obj.len() && (obj[si] == b',' || obj[si].is_ascii_whitespace()) {
                si += 1;
            }
        }

        let Some(do_pos) = find_subslice(obj, b"\"data_offsets\"") else {
            return Err(SafetensorsError::MalformedHeader);
        };
        let Some(dlb) = obj[do_pos..].iter().position(|&b| b == b'[') else {
            return Err(SafetensorsError::MalformedHeader);
        };
        let mut di = do_pos + dlb + 1;
        let o0 = parse_u64_ascii(obj, &mut di).ok_or(SafetensorsError::MalformedHeader)?;
        while di < obj.len() && (obj[di] == b',' || obj[di].is_ascii_whitespace()) {
            di += 1;
        }
        let o1 = parse_u64_ascii(obj, &mut di).ok_or(SafetensorsError::MalformedHeader)?;
        if o1 < o0 || data_offset.saturating_add(o1) > file_len {
            return Err(SafetensorsError::OutOfBounds);
        }

        summary.tensor_count += 1;
        if is_f32 {
            summary.f32_tensors += 1;
        }
        summary.total_tensor_bytes = summary.total_tensor_bytes.saturating_add(o1 - o0);

        if let Some(cb) = on_tensor.as_mut() {
            cb(&SafetensorsTensorMeta {
                name_start,
                name_len: name_end - name_start,
                rank,
                shape,
                data_start: o0,
                data_end: o1,
            });
        }
        i = obj_end;
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, GgufError, inspect_gguf};

    #[test]
    fn gguf_and_safetensors_zero_alloc_bounds_checks() {
        let bad: &[u8] = b"NOPE\x03\x00\x00\x00";
        assert_eq!(inspect_gguf::<&[u8], fn(&crate::gguf::GgufTensorMeta)>(&bad, None).unwrap_err(), GgufError::BadMagic);

        // Minimal synthetic valid GGUF v3 header with 1 tensor & 1 KV.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_kv
        let k = b"general.architecture";
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        let v = b"llama";
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        buf.extend_from_slice(v);
        let tname = b"blk.0.attn_q.weight";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname);
        buf.extend_from_slice(&2u32.to_le_bytes()); // 2 dims
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&16u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
        buf.extend_from_slice(&0u64.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + 16 * 34, 0);

        let slice = buf.as_slice();
        let sum = inspect_gguf::<&[u8], fn(&crate::gguf::GgufTensorMeta)>(&slice, None).unwrap();
        assert_eq!(&sum.arch[..sum.arch_len], b"llama");
        assert_eq!(sum.tensor_count, 1);
        assert_eq!(sum.total_tensor_bytes, 16 * 34);
        assert_eq!(GgmlType::Q8_0.block_layout(), (32, 34));

        let st_json = br#"{"w":{"dtype":"F32","shape":[4,8],"data_offsets":[0,128]}}"#;
        let st_sum = inspect_safetensors_header::<fn(&SafetensorsTensorMeta)>(
            st_json,
            st_json.len() as u64,
            8 + st_json.len() as u64 + 128,
            None,
        )
        .unwrap();
        assert_eq!(st_sum.tensor_count, 1);
        assert_eq!(st_sum.f32_tensors, 1);
        assert_eq!(st_sum.total_tensor_bytes, 128);
    }
}
