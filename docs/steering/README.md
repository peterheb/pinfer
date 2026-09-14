# The conciseness dataset, and where it came from

`concise_pairs.json` is Salvatore Sanfilippo's verbosity dataset from the
`dir-steering` directory of [antirez/ds4](https://github.com/antirez/ds4),
reshaped into the `{"pos", "neg"}` form `pinfer-tools steer --pairs` reads.

Upstream it is two plain-text files of 100 lines each, line `i` of one paired
with line `i` of the other:

    dir-steering/examples/succinct.txt   terse target prompts
    dir-steering/examples/verbose.txt    detailed contrast prompts

    succinct.txt:1  Answer in one short sentence: what is binary search?
    verbose.txt:1   Write a detailed, multi-paragraph explanation of what
                    binary search is, including intuition, preconditions,
                    and a small example.

Two things about it are worth saying plainly. It is a hundred pairs of
*prompts*, not of prompt-and-answer: nothing in it is a model's output, and
the contrast is carried entirely by how the question is asked. And the same
hundred topics appear on both sides, so the mean difference is a difference of
register with the subject matter cancelled out, which is the whole reason the
pairing is done this way.

The reshaping is mechanical — `pos` is the succinct line, `neg` is the verbose
one, in file order — and no line was edited, added or dropped. `pos` minus
`neg` therefore points from verbose toward succinct, and `pinfer`'s
`x += scale · v` makes a **positive** scale the terse direction. ds4 applies
its direction the other way round, as a projection removal
(`y -= scale · d · (d·y)`), where negative is the terse direction; the two
conventions are unrelated and the sign means the opposite thing in each.

ds4 is MIT-licensed (`LICENSE` at the repository root, "Copyright (c) 2026 The
ds4.c authors", with the ggml authors and DeepSeek also named), which covers
the example files; the MIT notice is reproduced below as that licence
requires.

`heldout_prompts.json`, `factual_probes.json` and `neutral.txt` are not from
ds4. They were written for this study, are not in the pairs, and share no
topic with them; they carry pinfer's own licence. The held-out prompts are
open questions with no length instruction in them, because a length
instruction in the prompt would be measuring the prompt.

## MIT License (antirez/ds4)

    MIT License

    Copyright (c) 2026 The ds4.c authors
    Copyright (c) 2023-2026 The ggml authors
    Copyright (c) 2023 DeepSeek

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.
