#[derive(Debug, Clone, PartialEq)]
pub enum CodeLanguage {
    Python,
    Rust,
    JavaScript,
    TypeScript,
    /// Regex-based fallback for unsupported languages.
    Generic,
}

impl CodeLanguage {
    fn as_lang_name(&self) -> &'static str {
        match self {
            CodeLanguage::Python => "python",
            CodeLanguage::Rust => "rust",
            CodeLanguage::JavaScript => "javascript",
            CodeLanguage::TypeScript => "typescript",
            CodeLanguage::Generic => "generic",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub enum ChunkerMode {
    /// Sliding-window word tokeniser (original behavior).
    #[default]
    Prose,
    /// Code-aware chunking for a specific language.
    Code(CodeLanguage),
    /// Auto-detect (default): split the input at triple-backtick fences, chunk text
    /// outside them as Prose and the body of each fence as code. Input without a
    /// fence is chunked exactly like Prose.
    Auto,
}

#[derive(Debug, Clone)]
pub struct ChunkerConfig {
    pub chunk_size: usize,
    pub overlap: usize,
    pub mode: ChunkerMode,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            chunk_size: 128,
            overlap: 20,
            mode: ChunkerMode::Auto,
        }
    }
}

/// Detect code language from triple-backtick fences.
/// Returns None if no fences are found (prose fallback).
pub fn detect_language(text: &str) -> Option<CodeLanguage> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```python") || trimmed.starts_with("```py") {
            return Some(CodeLanguage::Python);
        }
        if trimmed.starts_with("```rust") || trimmed.starts_with("```rs") {
            return Some(CodeLanguage::Rust);
        }
        if trimmed.starts_with("```javascript") || trimmed.starts_with("```js") {
            return Some(CodeLanguage::JavaScript);
        }
        if trimmed.starts_with("```typescript")
            || trimmed.starts_with("```ts")
            || trimmed.starts_with("```tsx")
        {
            return Some(CodeLanguage::TypeScript);
        }
        if trimmed.starts_with("```") && trimmed.len() > 3 {
            return Some(CodeLanguage::Generic);
        }
    }
    None
}

/// Chunk code text using regex boundary detection.
///
/// Boundaries are lines matching common top-level declaration patterns.
/// A chunk is all lines from one boundary (inclusive) to the next (exclusive).
/// Chunks that exceed `chunk_size * 2` characters are further split by line count.
fn chunk_code_regex(text: &str, lang: &CodeLanguage, config: &ChunkerConfig) -> Vec<String> {
    // Boundary patterns — prefixes that start a new logical code unit
    let is_boundary = |line: &str| -> bool {
        let s = line.trim_start();
        match lang {
            CodeLanguage::Python => {
                s.starts_with("def ")
                    || s.starts_with("async def ")
                    || s.starts_with("class ")
                    || s.starts_with("@")
            }
            CodeLanguage::Rust => {
                s.starts_with("fn ")
                    || s.starts_with("pub fn ")
                    || s.starts_with("pub(crate) fn ")
                    || s.starts_with("async fn ")
                    || s.starts_with("pub async fn ")
                    || s.starts_with("impl ")
                    || s.starts_with("pub impl ")
                    || s.starts_with("struct ")
                    || s.starts_with("pub struct ")
                    || s.starts_with("enum ")
                    || s.starts_with("pub enum ")
                    || s.starts_with("trait ")
                    || s.starts_with("pub trait ")
            }
            CodeLanguage::JavaScript | CodeLanguage::TypeScript => {
                s.starts_with("function ")
                    || s.starts_with("async function ")
                    || s.starts_with("export function ")
                    || s.starts_with("export async function ")
                    || s.starts_with("export default function")
                    || s.starts_with("class ")
                    || s.starts_with("export class ")
                    || s.starts_with("const ")
                    || s.starts_with("export const ")
            }
            CodeLanguage::Generic => {
                s.starts_with("def ")
                    || s.starts_with("class ")
                    || s.starts_with("fn ")
                    || s.starts_with("pub fn ")
                    || s.starts_with("pub(crate) fn ")
                    || s.starts_with("async fn ")
                    || s.starts_with("impl ")
                    || s.starts_with("struct ")
                    || s.starts_with("enum ")
                    || s.starts_with("trait ")
            }
        }
    };

    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return vec![];
    }

    // Split into logical blocks at boundary lines
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();

    for line in &lines {
        if is_boundary(line) && !current.is_empty() {
            blocks.push(current);
            current = Vec::new();
        }
        current.push(line);
    }
    if !current.is_empty() {
        blocks.push(current);
    }

    let max_chars = config.chunk_size * 2 * 6; // ~6 chars per word average
    let mut result = Vec::new();

    for block in blocks {
        let text = block.join("\n");
        if text.len() <= max_chars {
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() {
                result.push(trimmed);
            }
        } else {
            // Oversized block: split by line count
            let step = config.chunk_size.max(1);
            let mut start = 0;
            while start < block.len() {
                let end = (start + step).min(block.len());
                let sub = block[start..end].join("\n");
                let trimmed = sub.trim().to_string();
                if !trimmed.is_empty() {
                    result.push(trimmed);
                }
                start += step;
            }
        }
    }

    if result.is_empty() && !text.trim().is_empty() {
        // No boundaries found — fall back to prose chunking
        return sliding_window(text, config);
    }

    result
}

/// Declarations that get a chunk of their own.
#[cfg(not(target_arch = "wasm32"))]
const DEFINITION_KINDS: &[&str] = &[
    "function_definition",
    "class_definition",
    "decorated_definition",
    "function_item",
    "impl_item",
    "struct_item",
    "enum_item",
    "trait_item",
    "mod_item",
    "function_declaration",
    "class_declaration",
    "method_definition",
];

/// Statements that also get a chunk of their own, but only at the top level. Inside an
/// oversized definition they are packed by line instead.
#[cfg(not(target_arch = "wasm32"))]
const TOP_LEVEL_KINDS: &[&str] = &[
    "export_statement",
    "arrow_function",
    "lexical_declaration",
    "variable_declaration",
    "variable_declarator",
    "expression_statement",
];

/// Nodes that belong to the declaration that immediately follows them.
#[cfg(not(target_arch = "wasm32"))]
const LEADING_KINDS: &[&str] = &[
    "comment",
    "line_comment",
    "block_comment",
    "attribute_item",
    "decorator",
];

/// Wrappers that must not be separated from the declaration they wrap.
#[cfg(not(target_arch = "wasm32"))]
const WRAPPER_KINDS: &[&str] = &["export_statement", "decorated_definition"];

/// Start of the line holding `pos` if only whitespace precedes `pos` on it, else `pos`.
/// Keeps a definition's indentation with the definition.
#[cfg(not(target_arch = "wasm32"))]
fn line_start(source: &str, pos: usize) -> usize {
    let start = source[..pos].rfind('\n').map_or(0, |i| i + 1);
    if source[start..pos].trim().is_empty() {
        start
    } else {
        pos
    }
}

/// Byte offsets at which the source is cut so that declarations become separate
/// chunks. Only offsets are produced: every byte between two cuts is kept, whatever
/// kind of node (or parse error, or gap) it belongs to.
#[cfg(not(target_arch = "wasm32"))]
fn ast_cuts(root: tree_sitter::Node<'_>, source: &str, max_len: usize) -> Vec<usize> {
    let mut cuts = vec![0, source.len()];
    // Explicit stack: the depth of the tree is input-controlled.
    let mut stack = vec![(root, true)];
    while let Some((node, top_level)) = stack.pop() {
        let wrapper = WRAPPER_KINDS.contains(&node.kind());
        let mut leading: Option<usize> = None;
        let mut previous_end = node.start_byte();
        let mut cursor = node.walk();
        let children: Vec<_> = node.children(&mut cursor).collect();
        for (i, child) in children.iter().enumerate() {
            let kind = child.kind();
            let gap = source.get(previous_end..child.start_byte()).unwrap_or("");
            if gap.matches('\n').count() > 1 {
                leading = None; // a blank line detaches a comment from what follows
            }
            // Some grammars include the newline in a comment node.
            let text = source.get(child.byte_range()).unwrap_or("");
            previous_end = child.start_byte() + text.trim_end().len();

            if LEADING_KINDS.contains(&kind) {
                leading.get_or_insert(child.start_byte());
                continue;
            }
            let attached = leading.take().unwrap_or(child.start_byte());
            let is_unit =
                DEFINITION_KINDS.contains(&kind) || (top_level && TOP_LEVEL_KINDS.contains(&kind));
            if is_unit && !wrapper {
                cuts.push(line_start(source, attached));
                // A comment trailing on the same line stays with this unit.
                let end = children
                    .get(i + 1)
                    .filter(|next| {
                        next.kind().ends_with("comment")
                            && next.start_position().row == child.end_position().row
                    })
                    .map_or(child.end_byte(), |next| next.end_byte());
                cuts.push(end);
            }
            if child.end_byte() - child.start_byte() > max_len {
                stack.push((*child, false));
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// Split one segment into pieces of at most `max_len` bytes: whole lines where they
/// fit, otherwise at whitespace, otherwise at a character boundary. Nothing is dropped
/// except the whitespace at the split points.
#[cfg(not(target_arch = "wasm32"))]
fn pack_lines<'a>(segment: &'a str, max_len: usize, out: &mut Vec<&'a str>) {
    let mut rest = segment;
    while rest.len() > max_len {
        let mut limit = max_len;
        while !rest.is_char_boundary(limit) {
            limit -= 1;
        }
        if limit == 0 {
            limit = rest.chars().next().map_or(rest.len(), char::len_utf8);
        }
        let window = &rest[..limit];
        let has_text = |&i: &usize| !window[..i].trim().is_empty();
        let split = window
            .rfind('\n')
            .filter(has_text)
            .or_else(|| window.rfind(char::is_whitespace).filter(has_text))
            .unwrap_or(limit);
        out.push(&rest[..split]);
        rest = &rest[split..];
    }
    out.push(rest);
}

/// Turn contiguous pieces into chunks. A piece that is only punctuation (a closing
/// brace) joins the chunk before it, and a lone block header (`impl Foo {`,
/// `class Foo:`) joins the chunk after it, so neither becomes a memory by itself.
#[cfg(not(target_arch = "wasm32"))]
fn assemble_chunks(pieces: &[&str]) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    let mut carried = String::new();
    for piece in pieces {
        // Drop leading blank lines and trailing whitespace; keep indentation.
        let indent_at = piece.len() - piece.trim_start().len();
        let from = piece[..indent_at].rfind('\n').map_or(0, |i| i + 1);
        let body = piece[from..].trim_end();
        if body.is_empty() {
            continue;
        }
        let mut text = std::mem::take(&mut carried);
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(body);

        if !text.contains('\n') && (text.ends_with('{') || text.ends_with(':')) {
            carried = text;
        } else if !text.chars().any(char::is_alphanumeric) {
            match chunks.last_mut() {
                Some(last) => {
                    last.push('\n');
                    last.push_str(&text);
                }
                None => carried = text,
            }
        } else {
            chunks.push(text);
        }
    }
    if !carried.is_empty() {
        chunks.push(carried);
    }
    chunks
}

/// Returns chunks split at AST-meaningful boundaries. The chunks are consecutive
/// slices that together cover the whole source, so imports, comments, type aliases,
/// syntax errors and oversized functions are all retained. A definition longer than
/// `chunk_size * 3` bytes is split at nested definitions, then by line.
/// Falls back to the regex-based code chunker if tree-sitter parsing fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn chunk_code_ast(source: &str, lang: &str, chunk_size: usize) -> Vec<String> {
    let fallback = || {
        chunk_code_regex(
            source,
            &CodeLanguage::Generic,
            &ChunkerConfig {
                chunk_size,
                overlap: 0,
                mode: ChunkerMode::Prose,
            },
        )
    };
    let mut parser = tree_sitter::Parser::new();
    let language = match lang {
        "python" | "py" => tree_sitter_python::LANGUAGE.into(),
        "rust" | "rs" => tree_sitter_rust::LANGUAGE.into(),
        "javascript" | "js" => tree_sitter_javascript::LANGUAGE.into(),
        "typescript" | "ts" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        "tsx" => tree_sitter_typescript::LANGUAGE_TSX.into(),
        _ => return fallback(),
    };
    if parser.set_language(&language).is_err() {
        return fallback();
    }
    let Some(tree) = parser.parse(source, None) else {
        return fallback();
    };

    let max_len = chunk_size.saturating_mul(3).max(1);
    let mut pieces = Vec::new();
    for span in ast_cuts(tree.root_node(), source, max_len).windows(2) {
        pack_lines(&source[span[0]..span[1]], max_len, &mut pieces);
    }
    assemble_chunks(&pieces)
}

/// wasm32 build: tree-sitter (C parsers) is unavailable, so always use the
/// regex-based code chunker.
#[cfg(target_arch = "wasm32")]
pub fn chunk_code_ast(source: &str, _lang: &str, chunk_size: usize) -> Vec<String> {
    chunk_code_regex(
        source,
        &CodeLanguage::Generic,
        &ChunkerConfig {
            chunk_size,
            overlap: 0,
            mode: ChunkerMode::Prose,
        },
    )
}

/// Original sliding-window word tokeniser — behavior is unchanged.
fn sliding_window(text: &str, config: &ChunkerConfig) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();

    if words.is_empty() {
        return vec![];
    }

    if words.len() <= config.chunk_size {
        return vec![words.join(" ")];
    }

    let mut chunks = Vec::new();
    let step = config.chunk_size.saturating_sub(config.overlap).max(1);
    let mut start = 0;

    while start < words.len() {
        let end = (start + config.chunk_size).min(words.len());
        chunks.push(words[start..end].join(" "));
        if end == words.len() {
            break;
        }
        start += step;
    }

    chunks
}

/// One ordered piece of an `Auto` input.
#[derive(Debug, PartialEq)]
enum Span<'a> {
    Prose(&'a str),
    /// Body of a fence; `info` is what followed the opening backticks.
    Code {
        info: &'a str,
        body: &'a str,
    },
}

/// `(backtick count, info string)` if `line` opens a fence.
fn fence_open(line: &str) -> Option<(usize, &str)> {
    let line = line.trim();
    let ticks = line.len() - line.trim_start_matches('`').len();
    let info = line[ticks..].trim();
    // A backtick later in the line means inline code, not a fence.
    (ticks >= 3 && !info.contains('`')).then_some((ticks, info))
}

fn fence_closes(line: &str, ticks: usize) -> bool {
    let line = line.trim();
    line.len() >= ticks && line.bytes().all(|b| b == b'`')
}

/// Split `text` into prose and fenced code, in order. Only the fence lines themselves
/// are left out. A fence that is never closed runs to the end of the input; if it has
/// no info string it is more likely a stray marker, so it stays prose.
fn split_fences(text: &str) -> Vec<Span<'_>> {
    let mut spans = Vec::new();
    let mut prose_start = 0;
    // (backticks, info, offset of the opening line, offset of the body)
    let mut open: Option<(usize, &str, usize, usize)> = None;
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let next = offset + line.len();
        match open {
            None => {
                if let Some((ticks, info)) = fence_open(line) {
                    open = Some((ticks, info, offset, next));
                }
            }
            Some((ticks, info, opened_at, body_start)) => {
                if fence_closes(line, ticks) {
                    spans.push(Span::Prose(&text[prose_start..opened_at]));
                    spans.push(Span::Code {
                        info,
                        body: &text[body_start..offset],
                    });
                    prose_start = next;
                    open = None;
                }
            }
        }
        offset = next;
    }
    match open {
        Some((_, info, opened_at, body_start)) if !info.is_empty() => {
            spans.push(Span::Prose(&text[prose_start..opened_at]));
            spans.push(Span::Code {
                info,
                body: &text[body_start..],
            });
        }
        _ => spans.push(Span::Prose(&text[prose_start..])),
    }
    spans
}

/// Grammar name for a fence info string such as `python` or `rust,no_run`.
fn fence_language(info: &str) -> &'static str {
    let tag = info
        .trim_start_matches(['{', '.'])
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '{' | '}' | ':'))
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match tag.as_str() {
        "python" | "py" | "python3" => "python",
        "rust" | "rs" => "rust",
        "javascript" | "js" | "jsx" | "mjs" | "cjs" => "javascript",
        "typescript" | "ts" => "typescript",
        "tsx" => "tsx",
        _ => "generic",
    }
}

fn chunk_auto(text: &str, config: &ChunkerConfig) -> Vec<String> {
    let mut chunks = Vec::new();
    for span in split_fences(text) {
        match span {
            Span::Prose(prose) => chunks.extend(sliding_window(prose, config)),
            Span::Code { info, body } => {
                let mut code = chunk_code_ast(body, fence_language(info), config.chunk_size);
                // A bare language tag is markup. Anything longer (a title, a file
                // name, text typed after the backticks) is content and is kept.
                if info.split_whitespace().nth(1).is_some() || info.contains(',') {
                    match code.first_mut() {
                        Some(first) => *first = format!("{info}\n{first}"),
                        None => code.push(info.to_string()),
                    }
                }
                chunks.extend(code);
            }
        }
    }
    chunks
}

/// Chunk `text` according to `config.mode`.
///
/// - `Prose`: original sliding-window behavior.
/// - `Code(lang)`: code-aware chunking of the whole input for `lang`.
/// - `Auto`: prose outside triple-backtick fences, code chunking inside each fence,
///   in input order. Fences with an unsupported or missing language use the regex
///   code chunker.
pub fn chunk_text(text: &str, config: &ChunkerConfig) -> Vec<String> {
    match &config.mode {
        ChunkerMode::Prose => sliding_window(text, config),
        ChunkerMode::Code(lang) => chunk_code_ast(text, lang.as_lang_name(), config.chunk_size),
        ChunkerMode::Auto => chunk_auto(text, config),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_chunk_short_text() {
        let cfg = ChunkerConfig {
            chunk_size: 10,
            overlap: 2,
            mode: ChunkerMode::Prose,
        };
        let chunks = chunk_text("hello world foo bar", &cfg);
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn test_overlap() {
        let words: Vec<String> = (0..20).map(|i| i.to_string()).collect();
        let cfg = ChunkerConfig {
            chunk_size: 10,
            overlap: 3,
            mode: ChunkerMode::Prose,
        };
        let chunks = chunk_text(&words.join(" "), &cfg);
        assert!(chunks.len() > 1);
        let first: Vec<&str> = chunks[0].split_whitespace().collect();
        let second: Vec<&str> = chunks[1].split_whitespace().collect();
        let tail = &first[first.len() - cfg.overlap..];
        let head = &second[..cfg.overlap];
        assert_eq!(tail, head);
    }

    #[test]
    fn test_empty() {
        let cfg = ChunkerConfig::default();
        assert!(chunk_text("", &cfg).is_empty());
        assert!(chunk_text("   ", &cfg).is_empty());
    }

    #[test]
    fn test_auto_falls_back_to_prose_for_plain_text() {
        let prose = "This is a plain text sentence without any code fences or keywords.";
        let prose_cfg = ChunkerConfig {
            mode: ChunkerMode::Prose,
            ..ChunkerConfig::default()
        };
        let auto_cfg = ChunkerConfig {
            mode: ChunkerMode::Auto,
            ..ChunkerConfig::default()
        };
        // Auto on prose must produce identical output to Prose
        assert_eq!(chunk_text(prose, &prose_cfg), chunk_text(prose, &auto_cfg));
    }

    #[test]
    fn test_code_chunker_splits_on_fn_boundaries() {
        let code = "fn alpha() {\n    let x = 1;\n}\nfn beta() {\n    let y = 2;\n}\n";
        let cfg = ChunkerConfig {
            chunk_size: 128,
            overlap: 20,
            mode: ChunkerMode::Code(CodeLanguage::Rust),
        };
        let chunks = chunk_text(code, &cfg);
        assert!(
            chunks.len() >= 2,
            "expected at least 2 chunks, got {}",
            chunks.len()
        );
        assert!(chunks[0].contains("fn alpha"));
        assert!(chunks[1].contains("fn beta"));
    }

    #[test]
    fn test_js_code_chunker_splits_arrow_functions() {
        let code = "const sum = (a, b) => {\n  return a + b;\n};\n\nconst diff = (a, b) => {\n  return a - b;\n};\n";
        let cfg = ChunkerConfig {
            chunk_size: 128,
            overlap: 20,
            mode: ChunkerMode::Code(CodeLanguage::JavaScript),
        };
        let chunks = chunk_text(code, &cfg);
        assert!(
            chunks.len() >= 2,
            "expected at least 2 chunks, got {}",
            chunks.len()
        );
        assert!(chunks[0].contains("const sum"));
        assert!(chunks[1].contains("const diff"));
    }

    #[test]
    fn test_chunk_code_ast_handles_empty_input() {
        assert!(chunk_code_ast("", "python", 64).is_empty());
    }

    #[test]
    fn test_chunk_code_ast_falls_back_for_unsupported_language() {
        let chunks = chunk_code_ast("fn alpha() {\n  let x = 1;\n}\n", "unknown", 64);
        assert!(!chunks.is_empty());
    }

    fn auto(text: &str) -> Vec<String> {
        chunk_text(text, &ChunkerConfig::default())
    }

    /// Every whitespace-separated token of `input`, other than fence lines, must occur
    /// in the chunks, in the original order.
    fn assert_lossless(input: &str, chunks: &[String]) {
        let joined = chunks.join("\n");
        let mut rest = joined.as_str();
        for line in input.lines() {
            if line.trim_start().starts_with("```") {
                continue;
            }
            for token in line.split_whitespace() {
                let at = rest
                    .find(token)
                    .unwrap_or_else(|| panic!("lost {token:?} from {line:?}\n{chunks:#?}"));
                rest = &rest[at + token.len()..];
            }
        }
    }

    fn chunk_with<'a>(chunks: &'a [String], needle: &str) -> &'a str {
        chunks
            .iter()
            .find(|c| c.contains(needle))
            .unwrap_or_else(|| panic!("no chunk contains {needle:?}: {chunks:#?}"))
    }

    #[test]
    fn auto_keeps_python_and_the_prose_around_it_in_order() {
        let text = "Retry only idempotent requests.\n\n```python\nimport time\nfrom x import y\n\n# backoff helper\ndef retry(f):\n    return f()\n\nTIMEOUT = 5\n```\nNever retry a POST blindly.";
        let chunks = auto(text);
        assert_lossless(text, &chunks);
        assert_eq!(chunks[0], "Retry only idempotent requests.");
        assert_eq!(chunks.last().unwrap(), "Never retry a POST blindly.");
        assert!(chunk_with(&chunks, "def retry").starts_with("# backoff helper\ndef retry"));
        assert!(!chunks.iter().any(|c| c.contains("```")));
    }

    #[test]
    fn auto_keeps_rust_use_type_attributes_and_comments() {
        let text = "Lesson first.\n```rust\n//! module docs\nuse std::fmt;\ntype Id = u64;\nconst MAX: u8 = 3;\n\n/// Doc for S.\n#[derive(Debug)]\npub struct S; // trailing note\n\nstatic NAME: &str = \"n\";\n```\n";
        let chunks = auto(text);
        assert_lossless(text, &chunks);
        let item = chunk_with(&chunks, "pub struct S");
        assert!(
            item.starts_with("/// Doc for S.\n#[derive(Debug)]"),
            "{item}"
        );
        assert!(item.ends_with("// trailing note"), "{item}");
    }

    #[test]
    fn auto_keeps_js_and_ts_non_boundary_nodes() {
        for text in [
            "Before.\n```js\nimport a from 'a';\n// why\nif (a) { a(); }\nexport const b = 1;\n```\nAfter.",
            "Before.\n```ts\nimport type { A } from './a';\ninterface P { id: A }\ntype Q = P | null;\nenum E { X }\nexport class C {}\n```\nAfter.",
            "Before.\n```tsx\nexport const V = () => <div className=\"x\">hi</div>;\n```\nAfter.",
        ] {
            assert_lossless(text, &auto(text));
        }
    }

    #[test]
    fn auto_handles_multiple_fences_of_mixed_languages() {
        let text = "one\n```python\nx = 1\n```\ntwo\n```rust\nfn f() {}\n```\nthree\n```js\nconst y = 2;\n```\nfour";
        let chunks = auto(text);
        assert_eq!(
            chunks,
            [
                "one",
                "x = 1",
                "two",
                "fn f() {}",
                "three",
                "const y = 2;",
                "four"
            ]
        );
    }

    #[test]
    fn auto_keeps_unsupported_and_untagged_fences() {
        let text = "Run this:\n```bash\nset -e\n\n  cargo test --locked\n```\nand this:\n```\nSELECT 1;\n```\ndone";
        let chunks = auto(text);
        assert_lossless(text, &chunks);
        // Line structure survives inside a fence.
        assert!(chunk_with(&chunks, "set -e").contains("set -e\n\n  cargo test"));
    }

    #[test]
    fn auto_keeps_info_strings_that_carry_text() {
        let chunks = auto("```python title=billing/retry.py\nx = 1\n```");
        assert!(chunks[0].contains("billing/retry.py"), "{chunks:?}");
        let chunks = auto("```Remember to rotate the key\n```");
        assert_eq!(chunks, ["Remember to rotate the key"]);
    }

    #[test]
    fn auto_loses_nothing_with_empty_or_unclosed_fences() {
        assert_eq!(auto("before\n```python\n```\nafter"), ["before", "after"]);
        assert!(auto("```\n```").is_empty());
        for text in [
            "lesson\n```python\ndef f():\n    return 1",
            "lesson\n```rust\nfn f( {",
            "a stray marker\n```\nthen an ordinary sentence",
            "```js\nconst a = 1;\n```\nprose\n```",
            "```python\nx = 1```\ntrailing prose",
        ] {
            assert_lossless(text, &auto(text));
        }
    }

    #[test]
    fn auto_without_a_fence_is_identical_to_prose() {
        let prose = ChunkerConfig {
            mode: ChunkerMode::Prose,
            chunk_size: 8,
            overlap: 3,
        };
        let auto_cfg = ChunkerConfig {
            mode: ChunkerMode::Auto,
            ..prose.clone()
        };
        for text in [
            "",
            "  \n ",
            "plain words\n\nover   several lines with ``` in the middle of one of them",
            "```inline code``` starts this line, and def f(): is only mentioned in passing here",
        ] {
            assert_eq!(chunk_text(text, &auto_cfg), chunk_text(text, &prose));
        }
    }

    /// wasm32 has no tree-sitter: every code span goes through this path.
    #[test]
    fn regex_code_chunker_is_lossless() {
        let cfg = ChunkerConfig {
            chunk_size: 8,
            overlap: 0,
            mode: ChunkerMode::Prose,
        };
        let long: String = (0..40).map(|i| format!("    v{i} = {i}\n")).collect();
        let code = format!(
            "import os\n# note\nX = 1\n@cached\ndef f():\n{long}    return X\n\nprint(f())\n"
        );
        assert_lossless(
            &code,
            &chunk_code_regex(&code, &CodeLanguage::Generic, &cfg),
        );
    }

    #[test]
    fn oversized_functions_keep_signature_middle_and_end() {
        for (lang, open, line, close) in [
            (
                "python",
                "def big_one(a):",
                "    total_{i} = a + {i}",
                "    return 'END_MARK'",
            ),
            (
                "rust",
                "pub fn big_one() {",
                "    let v{i} = {i};",
                "    end_mark();\n}",
            ),
            (
                "js",
                "function big_one() {",
                "  const v{i} = {i};",
                "  return 'END_MARK';\n}",
            ),
            (
                "ts",
                "export function big_one(): string {",
                "  const v{i}: number = {i};",
                "  return 'END_MARK';\n}",
            ),
        ] {
            let body: Vec<String> = (0..80)
                .map(|i| line.replace("{i}", &i.to_string()))
                .collect();
            let code = format!("{open}\n{}\n{close}", body.join("\n"));
            let text = format!("```{lang}\n{code}\n```");
            let chunks = auto(&text);
            assert!(chunks.len() > 1, "{lang}");
            assert_lossless(&text, &chunks);
            assert!(chunks[0].contains("big_one"), "{lang}: {chunks:#?}");
            // A lone closing brace is never its own memory.
            assert!(chunks.iter().all(|c| c.chars().any(char::is_alphanumeric)));
            assert!(chunks.iter().all(|c| c.len() <= 128 * 3 + 8), "{lang}");
        }
    }

    #[test]
    fn oversized_container_splits_at_its_methods() {
        let method = |n: u32| {
            format!(
                "    /// Method {n}.\n    pub fn m{n}(&self) -> u32 {{\n        // {}\n        {n}\n    }}\n",
                "padding ".repeat(20)
            )
        };
        let code = format!(
            "impl Widget {{\n{}\n{}\n{}}}\n",
            method(1),
            method(2),
            method(3)
        );
        let chunks = chunk_code_ast(&code, "rust", 128);
        assert_lossless(&code, &chunks);
        assert_eq!(chunks.len(), 3, "{chunks:#?}");
        assert!(chunks[0].starts_with("impl Widget {\n    /// Method 1."));
        assert!(chunks[1].starts_with("    /// Method 2."), "{chunks:#?}");
        assert!(chunks[2].ends_with("}\n}"));
    }

    #[test]
    fn unparseable_and_unbreakable_input_is_retained() {
        for code in [
            "}}} ??? this is not ( valid rust".to_string(),
            "x".repeat(2_000),
            "é".repeat(900),
            format!("const s = \"{}\";", "word ".repeat(300)),
        ] {
            for lang in ["rust", "python", "js"] {
                let chunks = chunk_code_ast(&code, lang, 64);
                let strip = |s: &str| s.split_whitespace().collect::<String>();
                assert_eq!(strip(&chunks.concat()), strip(&code), "{lang}");
            }
        }
        assert!(!chunk_code_ast("é", "rust", 0).is_empty());
    }
}
