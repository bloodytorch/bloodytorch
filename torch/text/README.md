# torch.text

The byte-level byte-pair tokenizer of GPT-2 and many later models, read from a Hugging Face
`tokenizer.json`. It depends on no other `torch` package.

```blood
let tokenizer = torch.text.Tokenizer.load("gpt2/tokenizer.json")?
let ids = tokenizer.encode("Hello world")
let text = tokenizer.decode(ids)
```

`Tokenizer.from_json` takes the file's contents instead of its path. Special tokens such as
`<|endoftext|>` are recognized inside the text, so don't encode untrusted text that may contain them
if that matters to you.

A tokenizer that would split text differently is refused with `TokenizerError.Unsupported` rather
than read wrongly. That includes any with a normalizer, and any that isn't byte-level BPE.

## Files

- `tokenizer.blood`: `Tokenizer` and `TokenizerError`
- `characters.blood`: the Unicode letter and number categories, which decide where words end
