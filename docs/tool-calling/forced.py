"""Tokens in one rendered call, and how many of them the model chooses.

The call is get_weather(city="Paris", unit="celsius") as each template replays
it. 'chosen' = tokens that overlap the bytes of the name and the two values
(the name is chosen; once a key is chosen its spelling is forced after the
first token, but keys are counted as chosen here to stay conservative)."""
import os
from tokenizers import Tokenizer
D = os.path.expanduser('~/pinfer-models/dl/')
CALLS = {
    'Qwen3.5-0.8B': '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>',
    'granite-4.0-1b': '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    'LFM2.5-1.2B-Instruct': "<|tool_call_start|>[get_weather(city='Paris', unit='celsius')]<|tool_call_end|>",
    'gemma-4-E2B-it': '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,unit:<|"|>celsius<|"|>}<tool_call|>',
    'Llama-3.2-1B-Instruct': '{"name": "get_weather", "parameters": {"city": "Paris", "unit": "celsius"}}',
    'Spark-X2.5-1.7B': '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>unit</arg_key><arg_value>celsius</arg_value></tool_call>',
    'MiniCPM5-2B': '<function name="get_weather"><param name="city">Paris</param><param name="unit">celsius</param></function>',
    'K2-Horizon-0.9B': '<ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n<ifm|arg_key>unit</ifm|arg_key>\n<ifm|arg_value>celsius</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>',
}
CHOSEN = ['get_weather', 'city', 'Paris', 'unit', 'celsius']
for d, s in CALLS.items():
    enc = Tokenizer.from_file(D + d + '/tokenizer.json').encode(s, add_special_tokens=False)
    spans = []
    for w in CHOSEN:
        i = s.find(w)
        while i >= 0:
            spans.append((i, i + len(w)))
            i = s.find(w, i + 1)
    chosen = sum(1 for (a, b) in enc.offsets if any(a < y and b > x for x, y in spans))
    print('%-22s %3d tokens, %3d touch a chosen byte, %3d pure scaffolding' % (d, len(enc.ids), chosen, len(enc.ids) - chosen))
