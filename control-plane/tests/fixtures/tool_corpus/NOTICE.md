# Tool-call corpus: provenance and licence

`specimens.json` is a port of the 49 specimens of `serve/test_tool_corpus.py` from the Strata upstream
(`strata-upstream/main` at `870aedd9e1ebe1c91f94da93b59af17729f6c5c0`; the file was last changed by
`d71132738e615aef47ff22989673036bd04db63b`). The specimens are model output text, the tools a request declared, and what a
client must get back; they were produced by running the upstream file's specimen builders offline and writing the result as JSON.
Changes made here: reporter handles were removed from the `source` labels (issue numbers are kept); nothing else was edited.
The 8 `dsml-*` specimens are for DeepSeek-V4.1's DSML form, which this repository does not parse; they are kept so the file stays
a faithful copy and are skipped by the test.

The upstream licence applies to this directory:

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
