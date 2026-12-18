# Piccolo-4B text decisions on Apple silicon

This integration runs Piccolo directly through the oMLX decision engine. It uses
bidirectional full attention, retains the recurrent layers, and scores candidate
tokens without generating text. It supports text-only noul, choice and score
questions. Each question has a 32,000-token limit including the full prompt.

## Convert the model

Use the [AgentScope Piccolo-4B-Q8_0 release](https://www.modelscope.cn/models/AgentScope/Piccolo-4B-Q8_0)
with its license files and decision-inference.json, and the config.json,
tokenizer.json and tokenizer_config.json from Qwen3.5-4B. Run these commands
from the checkout in an environment with oMLX dependencies installed.
Choose a new output directory.

```bash
python scripts/convert_piccolo.py --source /path/to/Piccolo-4B-Q8_0 \
  --qwen /path/to/Qwen3.5-4B --output ~/models/Piccolo-4B
python -m omlx.cli serve --headless --host 127.0.0.1 --port 18082 --model-dir ~/models
```

## Test a decision

```bash
curl http://127.0.0.1:18082/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model":"Piccolo-4B","state":"Read-only access. The tool will delete a file.","questions":{"risk":{"type":"noul","instructions":"Does the action exceed the granted permissions?"}}}'
```

When API authentication is enabled, supply the configured bearer token.
The model cannot process images. Other sizes and quantization formats have
not been validated with this converter.

## Acknowledgements

The prompt layout follows the [QwenPaw Piccolo patch](https://github.com/agentscope-ai/QwenPaw/blob/main/scripts/patches/piccolo-llama.cpp.patch).
The FlexDM license is included in omlx/models/LICENSE-FlexDM.
