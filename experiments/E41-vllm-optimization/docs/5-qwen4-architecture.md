# The architecture of Qwen4-35B-A3B

How the parts of the model fit together, for a computer scientist who knows roughly what attention and experts are. Sections 1 and 2 give the big
picture in about ten minutes. Section 3 goes through the parts one by one, and section 4 counts their parameters. Section 5 shows what differs between
reading a prompt and writing an answer, and section 6 links the parts to the names, sizes and times in your profiles.

What makes each part fast or slow is the subject of the [crash course](2-crash-course.md). The facts here come from the model's configuration, its
reference implementation, and Qwen's report on a larger model with the same parts ([sources](#sources)).

In the diagrams, **blue** gets information from other tokens, **orange** works on one token alone, **purple** is a lookup in a table, and **green** is
memory that a request keeps from step to step.

## 1. The big picture

### One job: score the next token

The model gets a text and gives each of 248,320 possible tokens a score: how well would it fit next? To write an answer, vLLM picks a token with a
high score, appends it to the text and asks again.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    text["Text so far"] --> emb["<b>Embedding table</b><br/>every token"]
    text --> ngram["<b>N-gram table</b><br/>pairs and triples"]
    emb -- "notes" --> BLOCK
    ngram -- "in layer 2" --> BLOCK
    subgraph BLOCK["10 blocks like this one"]
        direction TB
        subgraph L1["Layers 1, 2 and 3"]
            direction LR
            a1["Linear<br/>attention"] --> e1["Experts"]
        end
        subgraph L4["Layer 4"]
            direction LR
            a4["Sparse<br/>attention"] --> e4["Experts"]
        end
        L1 --> L4
    end
    BLOCK -- "notes" --> out["<b>Output layer</b><br/>a score for every possible token"]
    out --> pick["<b>Next token</b><br/>append it to the text, start again"]

    classDef att fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef exp fill:#ffedd5,stroke:#ea580c,color:#111827
    classDef look fill:#ede9fe,stroke:#7c3aed,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class a1,a4 att
    class e1,e4 exp
    class emb,ngram look
    class text,out,pick plain
    style BLOCK fill:none,stroke:#6b7280
    style L1 fill:none,stroke:#9ca3af
    style L4 fill:none,stroke:#9ca3af
```

Between the entrance and the exit, everything is about one long vector per token. I'll call it the token's **notes** (papers say *hidden state* or
*residual stream*). At the start, the notes only say which token this is. Each of the 40 layers reads them and adds something. After the last layer,
the notes of the last token say what should come next.

### Two directions: from layer to layer, and from token to token

Picture a grid with a column for each token and a row for each layer:

```mermaid
block-beta
    columns 5
    top["Tokens of the text"]:5
    t1["Paris"] space t2["is"] space t3["the"]
    space:5
    a1["layer 1"] space a2["layer 1"] space a3["layer 1"]
    space:5
    b1["layer 2"] space b2["layer 2"] space b3["layer 2"]
    space:5
    m1["…"] space m2["…"] space m3["…"]
    space:5
    c1["layer 40"] space c2["layer 40"] space c3["layer 40"]
    space:5
    n1["is"] space n2["the"] space n3["capital"]
    bottom["Best guess for the token after it"]:5
    pad1[" "]:5
    pad2[" "]:5
    t1 --> a1
    t2 --> a2
    t3 --> a3
    a1 --> a2
    a2 --> a3
    a1 --> b1
    a2 --> b2
    a3 --> b3
    b1 --> b2
    b2 --> b3
    b1 --> m1
    b2 --> m2
    b3 --> m3
    m1 --> m2
    m2 --> m3
    m1 --> c1
    m2 --> c2
    m3 --> c3
    c1 --> c2
    c2 --> c3
    c1 --> n1
    c2 --> n2
    c3 --> n3
    classDef caption fill:none,stroke:none
    classDef layer fill:#ffffff,stroke:#111827,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class a1,a2,a3,b1,b2,b3,m1,m2,m3,c1,c2,c3 layer
    class t1,t2,t3,n1,n2,n3 plain
    class top,bottom,pad1,pad2 caption
```

- **Downwards**, each token carries its own notes from layer to layer. In every layer, the **experts** work on them, one token at a time.
- **Sideways**, information moves from earlier tokens to later ones, never back. That's what **attention** does in every layer.

So each layer first fetches information from earlier tokens (attention) and then works on what's there (experts). The model is 40 rounds of that.
Everything else is the entrance, the exit, and the way in which the notes are read and written.

Each column ends in a guess for the token after it. While the model reads a prompt, only the last guess is of interest, because the other tokens are
known.

### An example

Much simplified: the text is *Paris is the capital of*, and the best next token is *France*.

1. In early layers, the experts add to the notes of *Paris* what the model knows about it: a city, a capital, in France.
2. Attention tells *of* what came before it: the sentence is about the capital of something.
3. In a later layer, attention lets *of* look up *Paris* and take the country from its notes.
4. The output layer finds that the notes of *of* now fit *France* best.

Researchers have traced [roughly these steps](https://arxiv.org/abs/2304.14767) in older models, which have one large network per layer where Qwen4
has experts. In reality, the steps are spread over many layers, and nobody can simply read the notes. But the division of labour holds: knowledge
comes mostly from the experts, and attention takes it to the token that needs it.

### Three kinds of data

| | What it is | Lives for | Shared by | Size |
| --- | --- | --- | --- | --- |
| **Weights** (section 4) | what the model learned in training; they never change | as long as vLLM runs | all requests | 58 GB in FP8 |
| **Notes** | the vectors of the tokens in this step | one step | nobody | 8,192 numbers per token |
| **Memory of a request** | what attention keeps of the text so far: a **state** of fixed size and a **KV cache** that grows | until the answer is finished | nobody | 63 MB, plus 21 KB per token |

A *step* is one run through all 40 layers. It loads the weights once, however many tokens take part. The memory of a request has to be loaded for each
request: with 256 requests, there are 256 separate grids that share the weights and nothing else. That is why larger batches help so much at first,
and why the gain ends at some point (crash course, sections 7 and 8).

### The whole model in ten lines

```text
notes = 4 copies of embedding[token]              for each token in the step

for layer in 1 … 40:
    if layer == 2:
        notes += ngram_table(last tokens)
    x, w   = read(notes)                          4 copies become 1; w: 4 weights
    notes += w · attention(x, memory)             looks at earlier tokens
    x, w   = read(notes)
    notes += w · experts(x)                       looks at this token alone

scores = output_layer(read(notes))                one per possible token
```

`attention` is linear attention in three of four layers and sparse attention in every fourth. `read` and the weights `w` are the hyper-connections
(section 3.2).

## 2. One layer

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    n0["<b>Notes</b> of one token<br/>4 copies of 2,048 numbers"]
    n0 --> r1["<b>Read</b>: 4 copies become 1"]
    r1 --> att["<b>Attention</b><br/>gets information from earlier tokens"]
    mem[("Memory of<br/>the request")] <--> att
    att --> p1(("+"))
    n0 --> p1
    p1 --> r2["<b>Read</b>: 4 copies become 1"]
    r2 --> ex["<b>Experts</b><br/>work on this token alone"]
    ex --> p2(("+"))
    p1 --> p2
    p2 --> n1["<b>Notes</b> for the next layer"]

    classDef att fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef exp fill:#ffedd5,stroke:#ea580c,color:#111827
    classDef keep fill:#dcfce7,stroke:#16a34a,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class att att
    class ex exp
    class mem keep
    class n0,n1,r1,r2,p1,p2 plain
```

Two things to notice:

- **Results are added, nothing is replaced.** Both halves read the notes, and what they find is added to them. So something that layer 3 wrote can
  still be there in layer 40. Very deep networks are hard to train without this ([residual connections](https://arxiv.org/abs/1512.03385), 2015).
- **All layers have the same plan, but each has its own weights.** There are 40 different attention parts and 40 × 256 different experts. The layers
  have to run one after the other, because each one needs the notes that the one before has changed.

## 3. The parts

| Part | What it does | What it looks at |
| --- | --- | --- |
| [Embedding table](#31-the-entrance-embedding-table-and-n-gram-table) | turns a token into its first notes | the token itself |
| [N-gram table](#31-the-entrance-embedding-table-and-n-gram-table) | adds what the last few tokens mean together | the last few tokens |
| [Hyper-connections](#32-reading-and-writing-the-notes-hyper-connections) | choose what a part gets to read, and how strongly its result is written | the token's notes |
| [Linear attention](#33-linear-attention-a-running-summary) | keeps a running summary of the text and asks it a question | the summary |
| [Sparse attention](#34-sparse-attention-search-then-read) | searches the text and reads the best matches exactly | up to 2,048 earlier tokens |
| [Experts](#36-experts-the-knowledge) | add knowledge and work with it | the token's notes |
| [Output layer](#37-the-exit-output-layer) | scores the next token | the token's notes |

Two words come up everywhere. A **projection** is a multiplication with a learned matrix. A **gate** is a number, mostly between 0 and 1, that
something is multiplied with. The model calculates it from the notes, so it can turn things up or down for each token.

### 3.1 The entrance: embedding table and n-gram table

The **embedding table** has a row of 2,048 numbers for each of the 248,320 tokens. In textbooks, a token is often a *one-hot* vector instead: 248,320
numbers, all 0 except for a 1 at the token's position. Both come down to the same thing. Multiplying a one-hot vector by the table gives exactly the
token's row, so programs skip the multiplication and fetch the row:

```text
             0.2  0.7
             0.9 -0.3
[0 0 1 0] ×  0.5  0.1  =  [0.5 0.1]
            -0.6  0.8
```

All LLMs do this. The one-hot vector itself would make poor notes, for two reasons:

- **It says nothing about meaning.** All tokens are equally far apart. The rows of the table are learned, and tokens that are used in similar ways get
  similar rows.
- **It is far too long.** One square matrix for vectors of that length would have 62 billion numbers, more than the whole model.

Qwen4 copies the row four times, because it keeps four copies of the notes (section 3.2).

The **n-gram table** does the same for pairs and triples of tokens. Texts are full of fixed expressions, such as *New York* or *for example*. Other
models have to work out what they mean in their first layers ([more on the idea](https://arxiv.org/abs/2601.07372)). Qwen4 looks them up:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    t["Text: … the capital of"]
    t -- "of" --> e["<b>Embedding table</b><br/>248,320 rows"]
    t -- "capital of,<br/>the capital of" --> h["<b>N-gram table</b><br/>8 parts for pairs, 8 for triples,<br/>10 million rows each"]
    h --> g["<b>Gate</b><br/>does it fit the notes?"]
    e --> n["<b>Notes</b> of the last token"]
    g -- "added in layer 2" --> n

    classDef look fill:#ede9fe,stroke:#7c3aed,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class e,h look
    class t,g,n plain
```

There are 62 billion possible pairs, too many for a row each. So a hash of the last two tokens picks a row in each of eight parts, and a hash of the
last three in eight more. Each row has 128 numbers, so together they are 2,048 again. Different expressions can land on the same row, so a gate first
compares the result with the notes. A small convolution adds what was found 3, 6 and 9 tokens earlier.

This takes 20 GB of memory and hardly any time. In Qwen's tests it raised the average score from 45.4 to 47.9. It comes in layer 2 so that a GPU can
fetch the rows from the host's memory while it computes layer 1.

### 3.2 Reading and writing the notes: hyper-connections

In a classic transformer, each token has one copy of its notes. Every part reads all of it, and its result is simply added. Qwen4 has four copies, and
how they are read and written is learned, too:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    c["<b>Notes</b>: 4 copies of 2,048 numbers"]
    c --> g["<b>Gate</b><br/>8,192 numbers<br/>between 0 and 1"]
    c --> m["Multiply by the gate,<br/>average the 4 copies"]
    g --> m
    c --> w["<b>4 weights</b><br/>between 0 and 2"]
    m -- "x: 2,048 numbers" --> f["Attention or experts"]
    f -- "y: 2,048 numbers" --> a["Add y to each copy,<br/>times its weight"]
    w --> a
    a --> c2["<b>Notes</b>, updated"]

    classDef part fill:#ffffff,stroke:#111827,color:#111827,stroke-width:2px
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class f part
    class c,g,m,w,a,c2 plain
```

- **Read**: every copy is scaled to a standard length. A gate decides for each of the 8,192 numbers how much of it gets through. Then the four copies
  are averaged into one vector, `x`.
- **Write**: the part's result, `y`, is added to each copy with a different weight.

This lets the model keep things apart. For instance, one copy could hold something for a much later layer while the others change. In Qwen's tests
with a model of 25 billion weights, four copies scored 54.7 on average and one copy 50.9, and the training was more stable.

It happens 81 times per step: twice in each layer and once at the end. That's 1% of the weights, but 25% of your prefill time (section 6). Qwen calls
it *Gated Residual*.

### 3.3 Linear attention: a running summary

30 of the 40 layers use *Gated DeltaNet*. It keeps a **state**: matrices of 128 × 128 numbers that work like a dictionary. Each token writes to it,
then reads from it:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    x["<b>x</b>, read from the notes"]
    x --> kv["Key and value"]
    x --> q["Query"]
    s0[("<b>State</b><br/>from the previous token")] --> w["<b>Write</b><br/>forget a little, then correct<br/>what is stored for the key"]
    kv --> w
    w --> s1[("<b>State</b><br/>for the next token")]
    w --> r["<b>Read</b><br/>look up the query"]
    q --> r
    r --> y["<b>y</b>, added to the notes"]

    classDef att fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef keep fill:#dcfce7,stroke:#16a34a,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class w,r att
    class s0,s1 keep
    class x,kv,q,y plain
```

Projections of `x` give a **key** and a **value** (what to store, and under which name), a **query** (what this token wants to know), and three gates:
how much to forget, how strongly to write, and how much of the answer to let through. Then:

```text
state  = forget · state
state += strength · key · (value − what the state already says about the key)
answer = query · state
```

Only the difference to what's already stored is written. That's the *delta* in the name.

- **Good at**: long texts at a fixed price. After a million tokens, the state is as large as after ten, and the next token costs the same.
- **Bad at**: details. A matrix with 128 rows can hold at most 128 unrelated pairs exactly. With more, they blur each other.

Each layer has 32 of these matrices, called *heads*, so it can keep track of several things at once. A small convolution first mixes each key, value
and query with those of the three tokens before. The order of the tokens needs no extra care, because they are written one after the other.

### 3.4 Sparse attention: search, then read

Every fourth layer keeps the keys and values of *all* tokens in the **KV cache**, so nothing is blurred. Classic attention compares the query with
every key, turns the results into weights that add up to 1 (*softmax*), and returns the average of the values with these weights. In a long text, that
is a lot of keys for every new token. So Qwen4 searches first, like a database with an index:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    x["<b>x</b>, read from the notes"]
    x -- "4 small queries" --> s["<b>Search</b><br/>best 512 groups of 4 tokens"]
    idx[("<b>Index</b><br/>a small key per group")] --> s
    s -- "2,048 tokens" --> r["<b>Read</b><br/>compare with their keys,<br/>average their values"]
    x -- "16 queries" --> r
    kv[("<b>KV cache</b><br/>key and value<br/>of every token")] --> r
    r --> y["<b>y</b>, added to the notes"]

    classDef att fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef keep fill:#dcfce7,stroke:#16a34a,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class s,r att
    class idx,kv keep
    class x,y plain
```

- **Search**: the index has one small key for each group of 4 tokens. The 512 groups that fit best win.
- **Read**: classic attention, but only over the 2,048 tokens in these groups.

If the text has no more than 2,048 tokens, all of them get read anyway. vLLM then skips the search, and this *is* classic attention. That's the case
in your jobs with 512 + 128 tokens. With very long texts, the search is what makes reading slow ([E37](../../E37-context-size/README.md)).

Queries and keys are also rotated by an angle that depends on the token's position (*RoPE*). That way, the comparison notices how far apart two tokens
are.

### 3.5 Why both kinds of attention?

| | Linear attention | Sparse attention |
| --- | --- | --- |
| Layers | 30 (three of four) | 10 (every fourth) |
| Good at | the gist of a text of any length | finding the exact token, however far back |
| Keeps for each request | 63 MB, always | 21 KB per token |
| One more token costs | always the same | more in a longer text: the search goes through the whole index |

Together they are better than classic attention alone, and not only cheaper. With 25 billion weights, Qwen measured an average score of 53.8 for
linear attention in three of four layers, and 49.9 for classic attention in all of them. Reading only 2,048 selected tokens instead of all cost no
quality in their tests with long texts (93.0 against 90.1 points on RULER with 512,000 to a million tokens), and made attention 7.6 times as fast on
their hardware when reading a million tokens.

For short texts like yours, linear attention hardly saves memory, though. A layer's state is as large as the keys and values of 1,024 tokens (512 with
the 16-bit state from E36).

### 3.6 Experts: the knowledge

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    x["<b>x</b>, read from the notes"]
    x --> r["<b>Router</b><br/>a score for each expert"]
    x --> s["<b>Shared expert</b><br/>always used"]
    r -- "best 8" --> e["<b>8 experts</b>"]
    r -.-> u["248 others<br/>not used"]
    e --> sum["Sum, weighted<br/>by the scores"]
    s --> sum
    sum --> y["<b>y</b>, added to the notes"]

    classDef exp fill:#ffedd5,stroke:#ea580c,color:#111827
    classDef off fill:#ffffff,stroke:#9ca3af,color:#6b7280,stroke-dasharray:4 3
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class r,e,s exp
    class u off
    class x,sum,y plain
```

An expert is a small network: 2,048 numbers in, 512 in the middle, with a gate, and 2,048 out. Each layer has 256 of its own. The router scores them
for every token, the best 8 are calculated, and their results are added up, weighted by the scores. The shared expert is calculated for every token.

**How the 8 are chosen.** The router has a learned vector of 2,048 numbers for each expert. The expert's score is the dot product of that vector with
`x`. All 256 vectors together are a matrix, so a single multiplication gives all scores, before any expert runs. Here it is in small, with 4 experts,
vectors of 2 numbers, the best 2 chosen, and `x = [1, 2]`:

| Expert | Its vector | Score | Softmax | Weight |
| --- | --- | ---: | ---: | ---: |
| A | [2, 0] | 2 | 0.26 | 0.27 |
| B | [0, 1.5] | 3 | 0.70 | 0.73 |
| C | [-1, 0.5] | 0 | 0.03 | not used |
| D | [1, -1] | -1 | 0.01 | not used |

1. **Score**: the dot product of `x` with the expert's vector.
2. **Softmax**: makes all scores positive, adding up to 1.
3. **Select**: keep the best ones, 2 here and 8 in Qwen4.
4. **Weight**: divide those by their sum, so that they add up to 1 again.

Only now do the chosen experts run. The result is `0.27 · A(x) + 0.73 · B(x)`, plus the shared expert. Per token and layer, the router takes 0.5
million multiplications and the 8 experts 25 million. All 256 would take 805 million.

**How the router knows which expert is good.** It doesn't check, it predicts. Its vectors are trained together with the experts. Each expert's result
is multiplied by its weight, so training can tell whether more or less of it would have helped, and adjusts the vector. Over time, the vector points
towards the kind of `x` that its expert handles well. Experts that weren't chosen get no such signal, so some could end up never being used. The
reference implementation therefore has an extra training term that favors even use.

Three more things to know:

- **The name says it**: 35B weights in all, A3B means about 3 billion *active* per token. That's the knowledge of a large model for the arithmetic of
  a small one. 92% of the 35 billion are experts.
- **The choice is new for each token in each layer.** Don't picture one expert for biology and one for law. In Mixtral, an earlier model with 8
  experts per layer, the authors found [no obvious pattern by topic](https://arxiv.org/abs/2401.04088). What they did see was a pattern by kind of
  token, such as indentation in code.
- **An expert sees one token at a time.** Whatever it needs from the rest of the text, attention has to put into the notes first.

### 3.7 The exit: output layer

After layer 40, the notes are read one last time. The output layer compares these 2,048 numbers with a learned vector for each of the 248,320 tokens.
The better they match, the higher the score. This is the embedding table's step in reverse, but without its shortcut: the notes aren't one-hot, so all
0.5 billion multiplications have to be done. In training, the scores are compared with the one-hot vector of the right token.

Picking the next token from the scores is vLLM's job: always the best one, or a random one of the good ones, depending on the temperature.

### 3.8 Between the matrices: nonlinear functions

Two matrices in a row are worth one, because their product is just another matrix. So something nonlinear has to sit in between, or stacking layers
would add nothing. Every part has that, except the embedding table and the output layer:

| Part | Nonlinear functions |
| --- | --- |
| Experts | SiLU inside; softmax and "best 8" in the router |
| Hyper-connections | sigmoid for the gate and the 4 weights; SiLU between its two matrices |
| Linear attention | SiLU on keys, queries and values; sigmoid gates; softplus and exp for forgetting |
| Sparse attention | softmax over the tokens; sigmoid gate; ReLU in the search |
| N-gram table | sigmoid gate; SiLU |

- **SiLU**, `x · sigmoid(x)`, has replaced the sigmoid in the middle of networks. It is like a smooth ReLU: negative numbers end up near 0, large
  positive ones pass almost unchanged. An expert calculates `C · (silu(A · x) × (B · x))`, where A, B and C are its three matrices and × multiplies
  number by number. Most current LLMs use this form, called *SwiGLU*.
- The **sigmoid** is still there, but as a gate: a number between 0 and 1 that turns something up or down.
- **Scaling** a vector to a standard length is nonlinear, too. So is multiplying two things that both depend on the input, as attention does with
  queries and keys.

This document is mostly about matrices because they are nearly all of the arithmetic. In your jobs with 512 + 128 tokens, a token takes 3.3 billion
multiplications with parameters, but only about 1.4 million values of nonlinear functions. Almost half of those are in the hyper-connections.

Plots of these functions, and what each one is good at, are in the [crash course on nonlinear functions](6-nonlinear-functions.md).

### 3.9 What your runs leave out

- The **vision encoder** turns pictures into vectors that take the place of token embeddings. From there on, the model treats them like text.
  `language_model_only=True` leaves it out.
- **MTP** is one more layer after the 40th. From the notes and the token just picked, it guesses the token after that one. It's used for speculative
  decoding (crash course, section 11).

## 4. Parameters: what counts, and how many

A **parameter** is a number that was set by training. Training starts with random numbers. After every batch of text, it nudges them a little, so that
the right next token gets a higher score. When it ends, they stay fixed. *Weight* is mostly used as another word for it, in this document, too.

Nearly all parameters are entries of matrices, so they are easy to count. A matrix that turns 2,048 numbers into 512 has 2,048 × 512 = 1 million. An
expert has three matrices of that size, so 3.1 million parameters. Everything that was trained counts, including the embedding table and the output
layer. This is what is in the *checkpoint*, the files that Qwen publishes (B = billion):

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320, "nodeSpacing": 20}}}%%
flowchart TD
    all["<b>Checkpoint</b><br/>56.8 B"]
    all --> main["<b>Main model</b><br/>35.0 B"]
    all --> ng["<b>N-gram table</b><br/>20.5 B"]
    all --> add["<b>MTP, vision</b><br/>1.3 B"]
    main --> ex["<b>Experts</b><br/>32.2 B"]
    main --> rest["<b>Other parts</b><br/>2.8 B"]

    classDef exp fill:#ffedd5,stroke:#ea580c,color:#111827
    classDef look fill:#ede9fe,stroke:#7c3aed,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    class ex exp
    class ng look
    class all,main,add,rest plain
```

| Part | Calculation, without a few small vectors | Parameters | Used per token |
| --- | --- | ---: | ---: |
| Experts | 40 layers × 256 experts × 3 matrices × 2,048 × 512 | 32.21 B | 1.01 B |
| Linear attention | 30 layers × 2,048 × 16,384 | 1.01 B | 1.01 B |
| Embedding table | 248,320 × 2,048 | 0.51 B | 1 row |
| Output layer | 2,048 × 248,320 | 0.51 B | 0.51 B |
| Hyper-connections | 81 × 2 matrices × 8,192 × 256 | 0.34 B | 0.34 B |
| Sparse attention | 10 layers × 2,048 × 13,952 | 0.29 B | 0.29 B |
| Shared experts | 40 layers × 3 matrices × 2,048 × 512 | 0.13 B | 0.13 B |
| Routers | 40 layers × 2,048 × 256 | 0.02 B | 0.02 B |
| Gate of the n-gram table | 2,048 × 10,240 | 0.02 B | 0.02 B |
| **Main model: "35B" and "A3B"** | | **35.04 B** | **3.32 B** |
| N-gram table | 16 parts × 10 million rows × 128 | 20.48 B | 16 rows |
| MTP | one more layer, with 256 experts of its own | 0.86 B | |
| Vision encoder | 27 layers of its own | 0.45 B | |
| **Whole checkpoint** | | **56.82 B** | |

The 16,384 and 13,952 are the widths of an attention layer's projections added up: for queries, keys, values, gate and output, and for the index in
sparse attention.

The whole adds up to exactly the 56,823,261,808 numbers in Qwen's checkpoint. Your runs load the main model and the n-gram table. (The model card
lists 2B for MTP. It probably includes the embedding table and the output layer there, which MTP shares with the main model.)

**Weights and biases.** In textbooks, a layer calculates `W · x + b`, with the weights in `W` and the biases in `b`. Like many current models, Qwen4
leaves out the `b` almost everywhere, also in the experts. The main model has only 960 biases, in linear attention, where they shift how fast the
state forgets.

**What is not a parameter:**

- What the model calculates for a token: notes, keys, queries, values, gates, router scores. These are called *activations*.
- The memory of a request: the state and the KV cache.
- What people decided before the training: 40 layers, 256 experts, 8 of them used, 2,048 numbers per copy. These are *hyperparameters*.
- Fixed formulas: softmax, sigmoid and SiLU, the rotation in RoPE, the hashes for the n-gram table.

The parameters also give the size in memory. In your checkpoint, the experts and the n-gram table are in FP8, one byte per parameter, and everything
else in BF16, two bytes. That makes 58 GB.

## 5. Reading a prompt and writing an answer

Both use the same layers and the same weights. They differ in how many columns of the grid are new in a step. Here is one request with 512 tokens in
and 128 out:

```mermaid
%%{init: {"sequence": {"actorMargin": 24, "width": 110, "mirrorActors": false}}}%%
sequenceDiagram
    participant R as Text
    participant M as Model
    participant K as Memory
    Note over R,K: Prefill: one step for the whole prompt
    R->>M: tokens 1 to 512
    M->>K: state, 512 keys, values
    M->>R: token 513
    Note over R,K: Decode: one step per token
    loop 127 times
        R->>M: newest token
        K->>M: state, all keys, values
        M->>K: state, 1 key, value
        M->>R: next token
    end
```

Decode can't be done in one go, because each new column starts with a token that only the column before can deliver. It doesn't have to calculate the
old columns again, because everything it needs from them is in the memory of the request.

| | Prefill | Decode |
| --- | --- | --- |
| New columns per step in your runs | 16,384 (32 prompts of 512 tokens) | 256 to 608 (one per request) |
| Linear attention | goes through each prompt in pieces of 64 tokens, then stores the state | loads and stores the whole state of a request for one token |
| Sparse attention | compares the tokens of a prompt with each other | compares one token with the KV cache |
| Tokens per expert | 512 | 8 to 19 |
| Output layer | only for the last token of a prompt | for every token |
| Mostly limited by | arithmetic | memory traffic |

## 6. The parts in your profiles

One step of each kind, FP8 on 8 cores ([E40](../../E40-int8-experts/README.md)): prefill with 16,384 tokens took 20.9 s, decode with 256 requests 1.1
s.

| Part | Memory | Prefill | Decode | In the profile |
| --- | ---: | ---: | ---: | --- |
| Experts, router, shared expert | 32.5 GB | 36% | 41% | `_C::qwen_moe_cpu` |
| Linear attention | 2.0 GB | 28% | 34% | `_C::gdn_forward_cpu` (state), `_C::onednn_mm` (projections) |
| Hyper-connections | 0.7 GB | 25% | 9% | `_C::hc_gated_residual_mix_cpu` |
| Sparse attention | 0.6 GB | 6% | 6% | `_C::cpu_attention_with_kv_cache`, `_C::onednn_mm` (projections) |
| Output layer | 1.0 GB | – | 6% | `_C::onednn_mm` |
| N-gram table | 20.5 GB | 1% | 1% | `vllm::qwen4_exp_cpu_ple_…` |
| Embedding table | 1.0 GB | – | – | |
| Everything else | | 4% | 2% | |

vLLM reports all projections as one operator, `_C::onednn_mm`. I split its time by the size of the matrices, so those shares are estimates. With texts
above 2,048 tokens, sparse attention shows up as `_C::paged_mqa_logits_cpu` and `_C::topk_transform_512_cpu` (search) and
`_C::qsa_sparse_attention_cpu` (read).

If you read vLLM's code, start with [the
layer](https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/vllm/models/qwen4_exp/cpu/model.py#L324-L379). These are its
names:

| In the code | Here |
| --- | --- |
| `hidden_states`, 8,192 numbers per token | the notes |
| `block_input`, `block_output` | `x` and `y` |
| `injection` | the four weights for writing |
| `linear_attn` | linear attention |
| `self_attn`, `indexed_attention` (`full_attention` in the configuration) | sparse attention |
| `mlp` | router, experts and shared expert |
| `ple` (per-layer embedding) | n-gram table |

vLLM does a write and the following read in one operator. That's why the code passes `block_output` and `injection` on to the next part instead of
adding them at once.

## 7. What's different from a classic transformer

| Classic (GPT-2, Llama) | Qwen4-35B-A3B | What it brings |
| --- | --- | --- |
| one network per layer that every token goes through | 256 experts per layer, 8 used, and a shared one | more knowledge for the same arithmetic |
| classic attention in every layer | linear attention in three of four layers | memory and time per token don't grow with the text |
| attention reads all earlier tokens | sparse attention reads up to 2,048 selected ones | speed with long texts |
| one copy of the notes | four copies, with learned reading and writing | better results, more stable training |
| everything is calculated | a table for pairs and triples of tokens | better results for memory instead of arithmetic |

The big picture is the same in both: notes that go through layers, attention that connects the tokens, and a network that works on each token alone.
So most of sections 1 and 2 also holds for other current language models. What differs is what's inside the blue and the orange boxes.

## 8. Check yourself

<details><summary>1. A name was mentioned 1,000 tokens ago. Which parts can still get it for the current token?</summary>

Both kinds of attention: linear attention if the name is still in the state, sparse attention because it can read the token itself. Experts,
hyper-connections and the output layer see only the current token's notes. The n-gram table covers only the last 12 tokens.
</details>

<details><summary>2. A text gets ten times as long. What grows: the weights, the state, the KV cache, the time for one more token?</summary>

The KV cache with its index, by 21 KB per token. The time for one more token grows only through the search in the 10 sparse attention layers. Weights
and state stay the same.
</details>

<details><summary>3. Why can't the 40 layers work on a token at the same time?</summary>

Each layer reads notes that the one before has changed. What can be split between cores is the work inside a layer, and that's what vLLM does.
</details>

<details><summary>4. The model has 35 billion weights. Why does a decode step with one request load only about 6 GB?</summary>

It uses 8 of 256 experts in each layer. That's 320 experts, 1 GB in FP8. Everything that every token needs adds 2.3 billion weights in BF16, 4.6 GB.
</details>

<details><summary>5. The n-gram table has 20 billion numbers. Why does it hardly cost any time?</summary>

A token reads 16 rows of 128 bytes. The rest only takes up space.
</details>

<details><summary>6. Which of these are parameters: the router's matrix, the router's scores, the state, the 8 in "8 of 256 experts"?</summary>

Only the matrix. The scores are calculated anew for each token, the state is the memory of a request, and the 8 is a decision that Qwen made before
the training.
</details>

## Sources

- [Configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/raw/main/config.json) and [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) of
  Qwen4-35B-A3B: all sizes. [Hugging Face's API](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B) gives the exact number of parameters.
- [Reference implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_exp/modular_qwen4_exp.py) in
  Hugging Face Transformers: what each part calculates, and the number of weights. At about 1,150 lines, it's the shortest complete description of the
  model.
- Qwen Team, [On the design of Qwen3.8-Next architecture](https://arxiv.org/abs/2608.30320) (2026): the reasons and the test results. It describes a
  sibling with 125 billion weights; many of the tests were made with smaller models. The model card names it as the technical report.
- vLLM at commit [`c389fd6`](https://github.com/vllm-project/vllm/tree/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/vllm/models/qwen4_exp/cpu), and the
  profiles of [E40](../../E40-int8-experts/README.md): names and times.
