# The licenses that go with the model files

Each model file on models.pinfer.dev goes up with the texts its license asks
to travel with it. Each text has a content address of its own, as the file
does (`tools/models-upload.sh`), and models.json's `license.texts` names them.
Every text here is the licensor's own, byte for byte, as fetched on 2026-11-02:

| file | the text | from |
| --- | --- | --- |
| `apache-2.0.txt` | Apache License 2.0 | https://www.apache.org/licenses/LICENSE-2.0.txt, also the first 202 lines of pinfer's own `LICENSE` |
| `lfm1.0.txt` | LFM Open License v1.0 | `LICENSE` in LiquidAI/d1-2B; the copies in the LFM2.5 and LFM3 repos differ from it only in whitespace |
| `llama3.2-LICENSE.txt`, `llama3.2-USE_POLICY.md` | Llama 3.2 Community License Agreement and its Acceptable Use Policy | meta-llama/Llama-3.2-1B-Instruct at 9213176; the 3B's at 0cb88a4 are the same bytes |
| `llama3.2-NOTICE.txt` | the attribution notice | the words section 1.b.iii of the agreement asks for, in a "Notice" text file |
| `aion-mit.txt` | MIT License, Copyright (c) Microsoft Corporation | `LICENSE` in microsoft/Aion-1.0-Instruct-2.3B at 28902cb, fetched 2026-11-23; not yet on models.pinfer.dev |
| `openmdw-1.1.txt` | OpenMDW License Agreement 1.1 | `1.1/LICENSE.OpenMDW-1.1` in github.com/OpenMDW/OpenMDW, the text NVIDIA's Nemotron-3.5-Bolt-E4B card names |

Nemotron-3.5-Bolt-E4B was post-trained from Gemma 4 E4B, which is Apache-2.0,
so it carries `apache-2.0.txt` as well. MiMo-V2.6-Distill-Qwen-9B is MIT by
its card, which has no license file and no copyright line to quote, so its
entry links the card; its Qwen3.5-9B base is Apache-2.0, and it carries that
text. Ling-3.0-tiny is MIT by its card the same way, with no license file
and no copyright line, so it carries no text; the file's metadata names
the license and credits inclusionAI.
