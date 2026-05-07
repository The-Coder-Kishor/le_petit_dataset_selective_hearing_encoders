# Subject-Filtered Evaluation Examples

The decoder evaluation script now supports subject filtering using the `--subjects` argument.

## For the 3 subjects (sub01, sub02, sub04):

### SI Strategy
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/SI/qwen3_1.7b \
    --subjects 01 02 04
```

### IT Strategy
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/IT/qwen3_1.7b \
    --strategy IT \
    --subjects 01 02 04
```

### LoRA Strategy
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/LoRA/qwen3_1.7b \
    --strategy LoRA \
    --subjects 01 02 04
```

## Subject Argument Format

Both formats are supported:
- **Short form**: `--subjects 01 02 04`
- **Full form**: `--subjects sub-01 sub-02 sub-04`

The script automatically converts short IDs (01, 02, 04) to the directory format (sub-01, sub-02, sub-04).

## Output

When subjects are specified, the JSON output will include:
```json
{
  "subjects": ["sub-01", "sub-02", "sub-04"],
  "n": <number_of_samples_evaluated>,
  ...
}
```

And the console will display:
```
Decoder evaluation — IT | checkpoints/IT/qwen3_1.7b
Subjects: sub-01, sub-02, sub-04
Retrieval metrics (mean-pooled prefix):
  r@1     : 0.4523
  ...
```
