# Research Paper Notes

## PriMock57

URL: https://github.com/babylonhealth/primock57

### Dataset purpose:
To release a high quality public dataset of primary care consultation audio recordings, including
manual transcriptions and associated consultation notes, which is the basis of contributions:
1. a benchmark for ASR for primary care conversations;
2. a benchmark for automatic generation of consultation notes for primary care.

### Contents:
We present a dataset of 57 high quality mocked consultation audio recordings, their manually aligned
and diarised transcripts, and consultation notes. 

ASR Benchmark is performed for 5 systems - Kaldi, NeMo QuartzNet & Conformer, Google Cloud Speech-to-text(GCSTT),
Amazon Transcribe Medical (ATM) and Azure Speech-to-text(ASTT). Finally, we compute the Word Error Rate (WER)
for each utterance using SCTK’s sclite8 tool. Even though both are general domain, Google and Azure together are 
the best performing models on our dataset (p = 0:097). The base WER metric treats all words in a transcript as 
equally important; this may be less desirable in the clinical domain, where the correct transcription of specific 
clinical terms is expected to be more important.

Consultation Note Generation Benchmark: This was done across 4 models - BART-CNN, BERT-ext, Random & BART-finet.
The finetuned BART model scores highest with all metrics, while BART-CNN and BERT-ext fail to outperform the Random 
baseline model. This highlights the differences between consultation note generation and general-purpose summarisation.


### Why it suits this thesis ?
PriMock57 is suitable for the principal end-to-end experiments as it contains 57 mock primary-care consultations with 
audio, utterance-level manual transcripts and associated notes. It is a public dataset and permits direct comparison 
between reference and automatically produced transcripts

## ACI-bench

URL: https://github.com/wyim/aci-bench.

### Dataset construction
To mirror the reality, the aci-bench corpus consists of three subsets representing common modes of note generation from doctor-patient conversations: 
    - Virtual assistant (virtassist). In this mode, the doctor may use explicit terms to activate a virtual assistance
      device (e.g. “Hey Dragon show me the diabetes labs”) during the visit. This necessitates some behavioral changes
      on the part of the provider.
    - Virtual scribe (virtscribe). In this mode, the doctor may expect a separate scribe entity (automated or otherwise)
      to help create the clinical note. This subset is characterized by pre-ambles (e.g. short patient descriptions
      prior to a visit) and after-visit dictations (e.g. used to specify non-verbal parts of the visit such as the physical
      exam or to dictate the assessment and plan). The rest of the doctor-patient conversation will be natural and undisturbed.
    - Ambient clinical intelligence (aci). This data is characterized by natural conversation between a patient and a
      doctor; without explicit calls to a virtual assistant or additional language addressed to a scribe.

Transcripts from subsets virtassist and virtscribe were created by a team of 5+ medical experts including medical doctors, physician assistance, medical scribes, and clinical informaticians based on experience and studying real encounters. Subset aci was created with a certified doctor and a volunteer lay person, who must role-play a real doctor-patient encounter, given a list of symptom prompts. Clinical notes were generated using an automatic note generation system and checked and re-written by domain experts (e.g. medical scribes, or physicians). The virtscribe dataset includes the human transcription as well as an ASR transcript; meanwhile the virtassist and aci 
subsets were created with only a human transcription and ASR transcript available, respectively.


### Note-generation benchmark
Baseline experiments designed to benchmark the aci-bench Corpus are explained below. These experiments encompass various note-generation 
tasks and incorporate state-of-the-art note-generation techniques. To assess the robustness of note-generation techniques, we also 
examine the impact of different clinical doctor-patient dialogue transcript generation methods with and without human correction
on the quality of automatically generated clinical notes derived from these transcripts.

Note generation models: The experiments on note-generation models to benchmark the aci-bench Corpus are listed below:
 - Transcript-copy-and-paste: Previous research finds taking the longest sentence20 as dialogue summarization is
   a good baseline. In the spirit of this approach, we adopt several variations to generate the clinical note: (1) the
   longest speaker’s turn, (2) the longest doctor’s turn, (3) the first two and the last ten speaker’s turns, (4) the first
   two and the last ten doctors turns and (5) the entire transcript.
 - Retrieval-based: Borrowing from retrieval-based response generation21, we pose a simple baseline that retrieves
   a relevant note in the training corpus rather than generating new text. 
 - BART-based: We employ the SOTA transformer model, bidirectional autoregressive transformer (BART). We
   also include its two variants: (1) a version with continued pre-training on PubMed abstract24, aimed at learning
   domain-specific language and knowledge, and (2) a version fine-tuned on the SAMSum corpus25, designed to
   enhance the model’s performance on conversational summarization tasks. For all BART-based models, we use
   the BART-Large version.
 - LED-based We leverage the Longformer-Encoder-Decoder (LED) architecture26, which incorporates an attention
   mechanism that can scale up to longer sentences. LED-based models have the same limit of 16 K tokens.
   Because the transcript is long, LED overcomes the sentence length limit from BART. 

Prompt: “summarize the conversation to generate a clinical note with four sections: HISTORY OF PRESENT
ILLNESS, PHYSICAL EXAM, RESULTS, ASSESSMENT AND PLAN. The conversation is:”

### Evaluation approach
Automatic evaluation metrics: We employ a variety of widely-used automatic evaluation metrics to evaluate
performances in different perspectives. Specifically, we measure at least one lexical n-gram metric, an
embedding-based similarity metric, a learned metric, and finally an information extraction metric. We evaluate
the note generation performance both in the full note and in each division

### Relevance to this work
ACI-BENCH provides a larger collection of dialogue-note pairs designed for benchmarking automatic visit-note generation.
Related MEDIQA-Chat tasks established common evaluation settings for dialogue summarization and note generation. These 
resources are valuable for comparing the note-generation stage independently of audio quality. In the proposed design, 
ACI-BENCH will be used as a secondary benchmark rather than being merged with PriMock57 because their origins, note
formats and consultation distributions differ

## Evaluation Metrics paper

### Metrics examined
Contributions are as follows:
• We study the relevance and impact of a widerange of existing automatic evaluation metrics in clinical note generation.
• We propose and study four types of evaluation metrics for the task of automatic note generation: knowledge-graph 
  embedding-based metrics, customized model-based metrics, domain-adapted/fine-tuned metrics, and ensemble metrics.
• We compare these metrics with SOTA metrics by performing a wide evaluation with 21 metrics according to different 
  criteria such as factual correctness, hallucination, and omission rates.
• To perform a fact-based evaluation of the generated notes, we annotate seven datasets of automatically generated 
  clinical notes using key phrase- and fact-based annotation guidelines that we use to compute reference manual
  scores for the correlation study.

### Principal findings
While finding a relevant and generic evaluation metric for NLG systems remains a challenging task, our study shows that 
the solution to the problem is likely to be domain- and task-specific. In particular, metrics that did well on capturing 
factual accuracy did not necessarily capture critical aspects in clinical note generation such as hallucinations and key 
medical fact omissions. Our experiments also show that language-model based metrics and metric ensembles can outperform 
SOTA N-gram based measures such as ROUGE when reference summaries are not biased. The extensive measurements and new metrics 
evaluated in this paper are valuable for guiding decisions on which metrics will be most effective for researchers to use going
forward in their Automated Medical Note Generation scenarios.

### Limitations
While our research and empirical results support specific evaluation metrics for the task of clinical note generation according 
to a given evaluation criteria, more results, including testing on additional datasets are needed to further validate these findings.
Our manual annotations followed clear and structured guidelines, but could still contain some level of annotator bias and have an average Pearson inter-annotator-agreement of 0.67.

### Implications for this evaluation
Automatic evaluation of clinical notes is unsettled. Lexical metrics such as ROUGE can measure overlap with a reference note and semantic metrics can recognize paraphrases, but neither directly guarantees that every clinical statement is supported. Ben Abacha et al.
found that evaluation measures differ in their relationship with human judgements.