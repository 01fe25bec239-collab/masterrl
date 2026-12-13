//! Read the two GGUF v3 fields that must agree with the export request.
//! The quantizer may put general.file_type after the tokenizer arrays.
fn take<'a>(input: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (value, rest) = input.split_at_checked(len)?;
    *input = rest;
    Some(value)
}

fn count(input: &mut &[u8]) -> Option<usize> {
    usize::try_from(u64::from_le_bytes(take(input, 8)?.try_into().ok()?)).ok()
}

fn number(input: &mut &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(take(input, 4)?.try_into().ok()?))
}

fn string<'a>(input: &mut &'a [u8]) -> Option<&'a [u8]> {
    let len = count(input)?;
    take(input, len)
}

pub(super) fn facts(mut data: &[u8]) -> Option<(&'static str, Option<String>)> {
    if take(&mut data, 4)? != b"GGUF" || number(&mut data)? != 3 || count(&mut data)? == 0 {
        return None;
    }
    let mut format = None;
    let mut template = None;
    for _ in 0..count(&mut data)? {
        let key = string(&mut data)?;
        let kind = number(&mut data)?;
        if key == b"general.file_type" {
            if kind != 4 || format.is_some() {
                return None;
            }
            format = Some(match number(&mut data)? {
                1 => "f16",
                2 => "q4_0",
                7 => "q8_0",
                _ => return None,
            });
        } else if key == b"tokenizer.chat_template" {
            if kind != 8 || template.is_some() {
                return None;
            }
            template = Some(mrl_storage::sha256_hex(string(&mut data)?));
        } else {
            let (element, n) = if kind == 9 {
                (number(&mut data)?, count(&mut data)?)
            } else {
                (kind, 1)
            };
            if element == 8 {
                for _ in 0..n {
                    string(&mut data)?;
                }
            } else {
                let width = match element {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    _ => return None,
                };
                take(&mut data, n.checked_mul(width)?)?;
            }
        }
    }
    Some((format?, template))
}
