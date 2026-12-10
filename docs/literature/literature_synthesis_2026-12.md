# December 2026 - Literature Synthesis

## 1. The Sound of Healthcare (2024)

### Research objective
Research is multifaceted, focusing on improvements in general Word Error Rate (WER), Medical Concept WER (MC-WER) for the accurate 
transcription of essential medical terms, and speaker diarization accuracy. Additionally, we assess the role of LLM post-processing
in improving semantic textual similarity, thereby preserving the contextual integrity of clinical dialogues. Through a series of experiments, 
we compare the efficacy of zeroshot and Chain-of-Thought (CoT) prompting techniques in enhancing diarization and correction accuracy.

### Methodology
Methodology extends beyond word-for-word transcription but aims to capture the essence of medical dialogues with accuracy, effectiveness, and empathy.
Through a series of experiments, we compare the efficacy of zeroshot and Chain-of-Thought (CoT) prompting techniques in enhancing diarization
and correction accuracy. 

### Key findings
Findings demonstrate that LLMs, particularly through CoT prompting, not only improve the diarization accuracy of existing ASR systems
but also achieve state-of-the-art performance in this domain. This improvement extends to more accurately capturing medical concepts and enhancing the overall semantic coherence of the transcribed dialogues. These findings illustrate the dual role of LLMs in augmenting ASR outputs and independently excelling in transcription tasks, holding significant promise for transforming medical ASR systems and leading to more accurate and reliable patient records in healthcare settings.

### Relevance to my thesis
- Medical concept accuracy provides additional information beyond WER. 
- LLM post-processing can improve transcription and diarization. 

### Proposed research decisions
- Include medical concept evaluation.
- Keep raw ASR benchmarking separate from LLM correction.

### Limitations
Despite the promising results outlined in this study, it is important to acknowledge several limitations that invite further research. To begin, the PriMock57 dataset, while diverse and comprehensive, has limited demographic scope as a single dataset.  Similarly, the two-speaker exchanges in the dataset may not fully reflect complex clinical interactions involving multiple participants. Furthermore, our study’s use of LLMs did not extend to the direct processing of acoustic audio cues. Lastly, it is important to acknowledge that LLM-mediated transcription enhancement could hide systemic errors within the transcripts. This risk highlights the importance of thoughtful user interface design in real-world applications. Strategies such as integrating confidence scores and linking original audio recordings can enhance transparency and foster trust. These measures empower critical users, such as medical professionals and transcription reviewers, to more effectively identify and examine potential inaccuracies.

## 2. Clinical BERTScore (2023)

### Research objective
Automatic Speech Recognition (ASR) in medical contexts has the potential to save time, cut costs, increase report accuracy, and reduce
physician burnout. However, the healthcare industry has been slower to adopt this technology, in part due to the importance of avoiding
medically-relevant transcription mistakes. In this work, we present the Clinical BERTScore (CBERTScore), an ASR metric that penalizes
clinically-relevant mistakes more than others.

### Methodology
- Generate a collection of realistic medical sentences and transcripts with plausible ASR errors and collect preferences from 18 clinicians on
149 sentences. We publicly released this dataset for reference and future studies. This is the first public dataset of its kind.
- Present the Clinical BERTScore (CBERTScore) and demonstrate that it more closely matches clinician preferences on medical transcripts than
other ASR metrics (WER, BLEU, METEOR, BERTScore).
- Demonstrate that CBERTScore does not perform worse than other metrics on non-medical transcripts.

### Key findings
To collect and release a benchmark of clinician rater preferences on transcript errors, demonstrate that CBERTScore is more closely aligned with clinician preferences, and release the benchmark for the research community to continue to improve ASR in medical contexts.

### Relevance to my thesis
- CBERTScore aligns more closely with clinician preferences than conventional metrics in the reported study.

### Proposed research decisions
- Investigate CBERTScore as a supplementary metric.


## 3. Careless Whisper (2024)

### Research objective
To evaluate Open AI’s Whisper, a state-of-the-art automated speech recognition service outperforming industry competitors, as of 2023.

### Methodology
This research is focused on understanding potential disproportionate transcription hallucinations in AI-driven speech-to-text transcription 
technologies for people with speech impairment - specifically, aphasia. Aphasia is a language disorder wherein individuals have lowered 
ability to express themselves using speech and voice. It is critical to ensure that aphasic speakers are able to use speech-to-text tools, 
which tend to underperform without modeling techniques developed specifically tailored for aphasic speakers. Prior work has, in particular,
focused on using automated speech recognition tools for clinical assessment or clinical management and treatment of aphasia.

### Key findings
This work demonstrates that there are serious concerns regarding Whisper’s inaccuracy due to unpredictable hallucinations. It also
highlights that there are significant issues with the reproducibility of transcriptions in light of non-deterministic hallucinations. Most
importantly, however, there are implications for understanding the harms and biases arising from the disparate impacts on subpopulations
whose speech is likely to yield hallucinations. As shown above, there are specific harms that are produced by hallucinations
disproportionately for individuals with aphasia: the perpetuation of violence, the incorrect identification or association with someone,
and the false video-based authority.

### Relevance to my thesis
- ASR systems can generate phrases or sentences absent from the source audio. 
- Hallucinations can introduce risks in downstream applications. 

### Proposed research decisions
- Include hallucination analysis.
- Evaluate ASR-to-SOAP error propagation.

### Limitations
This work compares a relatively small set of aphasia speakers to control group speakers in a setting where they are being asked
a standard slate of interview questions. If a broader set of topics were to be discussed, it is possible that the scope of hallucinations
would be widened. Furthermore, we note that our tabulation of hallucinations is likely an undercount due to the initial restriction
on non-deterministically yielding different outcomes between the April and May 2023 API runs. Finally, there is one category of hallucinations that
we did not tabulate in the above counts due to the additional resources necessary to determine whether they would indeed qualify as a hallucination:
the appearance of other languages. 

## 4. Consolidated Research Findings
Findings:                                	
- Medical concept accuracy provides additional information beyond WER. 
- LLM post-processing can improve transcription and diarization. 	
- CBERTScore aligns more closely with clinician preferences than conventional metrics in the reported study. 
- ASR systems can generate phrases or sentences absent from the source audio. 
- Hallucinations can introduce risks in downstream applications. 

Proposed research decisions
- Include medical concept evaluation
- Keep raw ASR benchmarking separate from LLM correction.
- Investigate CBERTScore as a supplementary metric.
- Include hallucination analysis.
- Evaluate ASR-to-SOAP error propagation.

## 5. Proposed Evaluation Metrics
Metric	                                   Priority	                         Status
WER	                                       Essential	                    Already implemented
CER	                                       Essential	                    Already implemented
Substitutions, deletions and insertions	   Essential	                    Already implemented
Medical Concept WER	                       High	                            Implementation to investigate
CBERTScore	                               Supplementary	                Feasibility to investigate
Clinical negation errors	               Essential	                    Extend existing error analysis
Medication and dosage errors	           Essential	                    Extend existing error analysis
Hallucination assessment	               Essential	                    Define evaluation method
Speaker attribution accuracy	           High	                            Separate mixed-audio evaluation
Semantic similarity                        Optional	                        Potential overlap with CBERTScore
Inference latency / real-time factor	   Essential	                    Extend existing measurements
API cost	                               Essential for API comparison	    Pending

## 6. References
[1] The Sound of Healthcare: Improving Medical Transcription ASR Accuracy with Large Language Models
[2] Clinical BERTScore: An Improved Measure of Automatic Speech Recognition Performance in Clinical Settings (2023)
[3] Careless Whisper: Speech-to-Text Hallucination Harms