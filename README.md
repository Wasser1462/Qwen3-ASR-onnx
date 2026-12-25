# Export onnx model

```bash 
    bash run.sh
```

# Decode

```bash
    bash decode.sh
```

# Decoder logits modes

By default, the decoder exports logits for all input positions. Add
`--logits-mode last` to export only the final-position logits and reduce
prefill projection work. KV outputs still cover the full input sequence.
This mode requires a runtime that supports one-row prefill logits. INT8 logits
may differ from the final row of an `all` export.

# C++ Reference
 - https://github.com/k2-fsa/sherpa-onnx

# Acknowledgements
 - Thanks to the QwenLM team. A large portion of the code is from https://github.com/QwenLM/Qwen3-ASR
