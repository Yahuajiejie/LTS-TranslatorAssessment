# RBMT:Rule-Based Machine Translation

| How humans do translation                           | How machines do translation                      |
| --------------------------------------------------- | ------------------------------------------------ |
| Learn a foreign language                            | Setup stage                                      |
| Memorize words                                      | Develop lexicon                                  |
| Learn patterns                                      | Create rules                                     |
| Do translation                                      | Decoding stage                                   |
| Understand the sentence                             | Conduct parsing                                  |
| Choose between a literal and a flexible translation | Produce literal translation at word/phrase level |



# Parsing

## Constituent Structure （syntatic）

**Recursive structure** refers to the ability of a language to embed linguistic elements within similar or identical structures,  creating a hierarchical and potentially infinite set of expressions. These recursive structure can be represented and implemented using **rewriting rules**, a set of  instructions that define how one sequence of symbols can be replaced by another sequence of symbols.

The core tool of rewriting rules is **Phrase structure**, which is an ordered, labelled tree that expresses hierarchical relations among a group of words called phrases, or syntactic constituents. Specifically, constituency refers to a relation between a linguistic unit, i.e constituent and the larger unit that it is a part of. 

Phrase structure is a tree that allows for the replacement of a constituent with a structure that includes the same type of constituent, therefore it realizes the recursion.

## Dependency Structure （sematic)

**Dependency grammar** is an alternative representation of sentence structure, developed by **Lucien Tesnière** in *Elements of Structural Syntax* (published posthumously in 1959). Unlike constituency structure, which groups words into hierarchical constituents, dependency grammar focuses on the **grammatical relationships between individual words**.

**Dependency** refers to the connection between linguistic units through **directed links**, emphasizing binary grammatical relations between words. In **Dependency Grammar (DG)**, each word is connected to another word through a dependency relationship, where one word is the **head (or governor)** and the other is the **dependent**. The head governs the dependent, establishing a directional relationship between them.

The **verb** is considered the driving force of a dependency structure and usually serves as its **root**. Other words are connected either directly or indirectly to the root verb, representing participants of the action, their features, or the circumstances in which the action takes place. Therefore, dependency structures capture the relationships between words rather than grouping them into hierarchical constituents.

In a **NP**, the head noun determines the form of its dependent adjectives, reflecting various **agreement features**, such as **grammatical gender, number, and case**. This is particularly apparent in languages such as French, German, and Russian. In a dependency tree, the head noun acts as the central node, and its dependent adjectives are connected to it through directed links.



# Type of RBMT

<div style="max-width:740px;margin:16px auto;padding:18px 16px 12px;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;">
  <div style="text-align:center;font-size:15px;font-weight:700;color:#1e293b;margin-bottom:8px;">Vauquois Triangle（沃夸三角 · 机器翻译层次模型）</div>
  <svg viewBox="0 0 720 322" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;margin:0 auto;">
    <defs>
      <marker id="vt-arrow-gray" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#64748b"/>
      </marker>
      <marker id="vt-arrow-teal" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#0d9488"/>
      </marker>
      <marker id="vt-arrow-blue" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#2563eb"/>
      </marker>
      <marker id="vt-arrow-amber" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#d97706"/>
      </marker>
    </defs>
    <!-- 三角形背景轮廓 -->
    <polygon points="360,44 108,278 612,278" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="5 4"/>
    <!-- 左侧斜边：Analysis -->
    <line x1="68" y1="246" x2="286" y2="38" stroke="#64748b" stroke-width="2" marker-end="url(#vt-arrow-gray)"/>
    <text x="158" y="128" fill="#475569" font-size="12.5" font-weight="600" text-anchor="middle" transform="rotate(-43.5 158 128)">Analysis（分析 ↑）</text>
    <!-- 右侧斜边：Generation -->
    <line x1="434" y1="38" x2="652" y2="246" stroke="#64748b" stroke-width="2" marker-end="url(#vt-arrow-gray)"/>
    <text x="562" y="128" fill="#475569" font-size="12.5" font-weight="600" text-anchor="middle" transform="rotate(43.5 562 128)">Generation（生成 ↓）</text>
    <!-- 第4层：Interlingua -->
    <rect x="266" y="16" width="188" height="44" rx="22" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2"/>
    <text x="360" y="35" text-anchor="middle" fill="#6d28d9" font-size="13.5" font-weight="700">Interlingua</text>
    <text x="360" y="51" text-anchor="middle" fill="#64748b" font-size="11">中间语言（无需转换）</text>
    <!-- 第3层：Semantic Transfer -->
    <rect x="196" y="96" width="110" height="38" rx="7" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>
    <text x="251" y="119" text-anchor="middle" fill="#0f766e" font-size="12" font-weight="600">源语义表示</text>
    <rect x="414" y="96" width="110" height="38" rx="7" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>
    <text x="469" y="119" text-anchor="middle" fill="#0f766e" font-size="12" font-weight="600">目标语义表示</text>
    <line x1="312" y1="115" x2="406" y2="115" stroke="#0d9488" stroke-width="2" marker-end="url(#vt-arrow-teal)"/>
    <text x="360" y="107" text-anchor="middle" fill="#0d9488" font-size="11.5" font-weight="600">Semantic Transfer</text>
    <text x="360" y="130" text-anchor="middle" fill="#64748b" font-size="10.5">语义转换</text>
    <!-- 第2层：Syntactic Transfer -->
    <rect x="126" y="172" width="116" height="38" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
    <text x="184" y="195" text-anchor="middle" fill="#1d4ed8" font-size="12" font-weight="600">源句法结构</text>
    <rect x="478" y="172" width="116" height="38" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
    <text x="536" y="195" text-anchor="middle" fill="#1d4ed8" font-size="12" font-weight="600">目标句法结构</text>
    <line x1="248" y1="191" x2="470" y2="191" stroke="#2563eb" stroke-width="2" marker-end="url(#vt-arrow-blue)"/>
    <text x="360" y="183" text-anchor="middle" fill="#2563eb" font-size="12" font-weight="600">Syntactic Transfer（句法转换）</text>
    <text x="360" y="206" text-anchor="middle" fill="#64748b" font-size="10.5">成分结构 / 依存树转换与调序</text>
    <!-- 第1层：Direct Translation -->
    <rect x="36" y="254" width="144" height="44" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
    <text x="108" y="273" text-anchor="middle" fill="#b45309" font-size="12.5" font-weight="700">Source Language</text>
    <text x="108" y="289" text-anchor="middle" fill="#64748b" font-size="10.5">源语言表层文本</text>
    <rect x="540" y="254" width="144" height="44" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
    <text x="612" y="273" text-anchor="middle" fill="#b45309" font-size="12.5" font-weight="700">Target Language</text>
    <text x="612" y="289" text-anchor="middle" fill="#64748b" font-size="10.5">目标语言表层文本</text>
    <line x1="186" y1="276" x2="532" y2="276" stroke="#d97706" stroke-width="2" marker-end="url(#vt-arrow-amber)"/>
    <text x="360" y="268" text-anchor="middle" fill="#d97706" font-size="12" font-weight="600">Direct Translation（直接翻译 / 逐词替换）</text>
    <text x="360" y="292" text-anchor="middle" fill="#64748b" font-size="10.5">← 越往下分析越浅，但转换跨度越长、规则越复杂 →</text>
  </svg>
</div>

## Direct approach

only word-to-word replacement 1）look up morphemes in a lexicon 2） map them directly

## Transfer approach

Transfer approcah ischaracterized by a  transfer component that performs the translation on a linguistic abstraction level such as syntax or semantics.

**Thematic rules** represent the specific functions that different noun phrases, often reffered to as arguments, play in relation to the action or state described by the verb 

- agent : the entity performing the action
- patient : the entity affencted by the action
- theme : the entity involved in action

## Interlingual approach

These approaches try to remove the transfer stage by proposing the use of truly interlingual intermediate representations, which is independent of a certain language.

MT = analysis (source language -> language-independent intermediate representation) + generation(representation -> TL)



# SMT:Statistical-Machine Translation

a class of approaches that attempt to build probabilistic models of adequacy and fluency, and then combine these two models to choose the most probable translation

**basic idea of SMT** 

The core of SMT consists of two probabilistic models: the **Translation Model** and the **Language Model**. The **Translation Model** estimates the probability \(P(f\mid e)\), indicating how well a foreign sentence (f) corresponds to an English sentence (e). It focuses on the **adequacy** of translation, ensuring that the translated sentence contains the necessary words in roughly the right places to account for the original sentence.

The **Language Model** estimates the probability \(P(e)\) of an English sentence occurring in the language. It focuses on **fluency**, assigning higher probabilities to well-formed and natural English sentences, regardless of their connection to the original foreign sentence.

The two models work together to find the most probable translation. Brown et al. (1993) formulated this idea in the **Fundamental Equation of Machine Translation**:
\[
\hat{e}=\arg\max_e P(e\mid f)
\]
By applying **Bayes' theorem**, this equation can be rewritten as:
\[
\boxed{\hat{e}=\arg\max_e P(e)P(f\mid e)}
\]
Since (P(f)) is constant for a given foreign sentence, it can be omitted during maximization. Therefore, the best translation is the English sentence that maximizes the product of the language model probability and the translation model probability.



## IBM models

 IBM models = Translation model  calculating \(P(f\mid e)\) + n-gram  language model calculating \(P(e)\)



Language model is an n-gram model which calculate the probabilty of a word given its context, where the context consists of the preceding (n-1) words. They are trained on the monolingual corpora, and can estimate probabilities for individual words as well as complete sentences.
\[
P(s)=\prod_{i=1}^{m}P(w_i\mid w_{i-n+1},\ldots,w_{i-1})
\]


**IBM Models** refer to a series of five statistical translation models developed by Brown et al. to estimate the translation model probability \(P (f\mid e)\). **Each model improves on its predecessor, and earlier models provide initial parameter estimates for later models.**

To calculate P(f|e), they need to parameterize **string rewriting ( not string itself !)**  into four compones

- word fertilities (the probability that a source-language word generates a certain number of target-language words)
- word-for-word (the probability that a TL word is the translation of SL word)
- target position for word reordering (the probabilty that a target position will be chosen for a SL word)
- spurios word insertion(the probability that an additional word will be inserted at any point in a sentence.)

These parameters are used to define **alignments** between source sentences and their translations.



**IBM Model 1** is the simplest of the five IBM translation models. It makes several simplifying assumptions:

- It ignores distortion (word reordering) probabilities.
- It ignores spurious word insertion.
- Each word is assumed to have a fertility of one.

Under these assumptions, the alignment probabilities depend only on the **word-for-word translation parameter values**.

The translation values \(t\) estimated from IBM Model 1 are then given as the starting conditions to IBM Model 2 which adds further complexity of the distortion probabilities \(d\) to the calulation of the probability of alignments. The \(t\) and \(d\) values produced are transferred to Model 3. Model 3 introduces the concept of fertility, the ability that allows one word in the SL to generate several words in the TL. The fertility value is then equal to the number of target words that a source word induces. Model 4 adds an alignment model with relative positions which encourage reordering of whole constituents and also introduces word classes for obtaining better probability estimates. Model 5 fixes deficiencies introduced in previousmodels which allowed multiple assignment of the same target position. 



# NMT Neuron-Machine Translation

No need to elaborate further. Just remember that NMT excels in feature extraction, meaning it does not rely on artificially defined alignment rules between sentences from different languages.