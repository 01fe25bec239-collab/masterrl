//! Match the pinned PyArrow writer in local_generate.py. Derive the page headers,
//! plain values and footer from bounded JSONL rows and registered model IDs. No
//! worker-controlled lengths, offsets or compression are used to allocate or read.

use super::{Answer, Settings};
use polars_parquet_format::{thrift::protocol::TCompactOutputProtocol, *};

const COLUMNS: [&str; 7] = [
    "prompt",
    "model",
    "sample",
    "completion",
    "model_version_id",
    "tokens",
    "finish",
];

pub(super) fn verify(rows: &[Answer], settings: &Settings, bytes: &[u8]) -> Option<()> {
    let mut rest = bytes.strip_prefix(b"PAR1")?;
    let count = rows.len() as i64;
    let models: Vec<_> = settings
        .model_version_ids
        .iter()
        .map(ToString::to_string)
        .collect();
    let mut schema = vec![SchemaElement::new(
        None,
        None,
        FieldRepetitionType::REQUIRED,
        "schema".into(),
        COLUMNS.len() as i32,
        None,
        None,
        None,
        None,
        None,
    )];
    let mut columns = Vec::new();
    for name in COLUMNS {
        let string = matches!(name, "completion" | "model_version_id" | "finish");
        let ty = if string {
            Type::BYTE_ARRAY
        } else {
            Type::INT64
        };
        schema.push(SchemaElement::new(
            ty,
            None,
            FieldRepetitionType::REQUIRED,
            name.into(),
            None,
            string.then_some(ConvertedType::UTF8),
            None,
            None,
            None,
            string.then(|| LogicalType::STRING(StringType::new())),
        ));

        // Required, flat fields need no repetition or definition levels.
        let mut page = Vec::new();
        for row in rows {
            let value = match name {
                "prompt" => row.prompt as i64,
                "model" => row.model as i64,
                "sample" => row.sample as i64,
                "tokens" => i64::from(row.tokens),
                _ => {
                    let text = match name {
                        "completion" => &row.completion,
                        "model_version_id" => &models[row.model],
                        _ => &row.finish,
                    };
                    page.extend_from_slice(&(text.len() as u32).to_le_bytes());
                    page.extend_from_slice(text.as_bytes());
                    continue;
                }
            };
            page.extend_from_slice(&value.to_le_bytes());
        }
        let len = page.len() as i32;
        let data = DataPageHeader::new(
            count as i32,
            Encoding::PLAIN,
            Encoding::RLE,
            Encoding::RLE,
            Statistics::new(None, None, None, None, None, None, None, None),
        );
        let header = PageHeader::new(PageType::DATA_PAGE, len, len, None, data, None, None, None);
        let mut encoded = Vec::new();
        header
            .write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut encoded))
            .ok()?;
        let offset = (bytes.len() - rest.len()) as i64;
        rest = rest
            .strip_prefix(encoded.as_slice())?
            .strip_prefix(page.as_slice())?;
        let size = (encoded.len() + page.len()) as i64;
        let meta = ColumnMetaData {
            type_: ty,
            encodings: vec![Encoding::RLE, Encoding::PLAIN],
            path_in_schema: vec![name.into()],
            codec: CompressionCodec::UNCOMPRESSED,
            num_values: count,
            total_uncompressed_size: size,
            total_compressed_size: size,
            key_value_metadata: None,
            data_page_offset: offset,
            index_page_offset: None,
            dictionary_page_offset: None,
            statistics: None,
            encoding_stats: Some(vec![PageEncodingStats::new(
                PageType::DATA_PAGE,
                Encoding::PLAIN,
                1,
            )]),
            bloom_filter_offset: None,
            bloom_filter_length: None,
            size_statistics: string
                .then(|| SizeStatistics::new(i64::from(len) - count * 4, vec![], vec![])),
        };
        columns.push(ColumnChunk::new(
            None, 0, meta, None, None, None, None, None, None,
        ));
    }
    let size = (bytes.len() - rest.len() - 4) as i64;
    let group = RowGroup::new(columns, size, count, None, 4, size, None);
    let footer = FileMetaData::new(
        2,
        schema,
        count,
        vec![group],
        None,
        "parquet-cpp-arrow version 26.0.1".to_owned(),
        vec![ColumnOrder::TYPEORDER(TypeDefinedOrder::new()); COLUMNS.len()],
        None,
        None,
    );
    let mut encoded = Vec::new();
    footer
        .write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut encoded))
        .ok()?;
    encoded.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
    encoded.extend_from_slice(b"PAR1");
    (rest == encoded).then_some(())
}
