# ScholarShell: Inclination Score

## 1. Problem and users

Sales teams must decide which conversations deserve follow-up and which parts of their scripts
may be helping or hurting. A conversation can contain a price objection, a question or a change
in tone that is easy to miss across many leads. The intended users are sales representatives and
managers who review conversations, prioritize outreach and reflect on sales practices.

Without this product, a representative or manager must read conversations and rely on individual
judgment, notes or existing lead-management practices to choose whom to contact and what to
review.

Inclination Score is a decision-support prototype, not a way to know a customer's intentions.
Its central question is whether conversation history can help rank outcomes and highlight moments
for a person to examine. A score is not a guarantee of purchase, and a suggested sales move is
not proof that the move causes a customer to buy.

## 2. Product

The product combines an NLP pipeline, a Python data API and a React web workspace. Pipeline
and Leads present scored conversations and statuses; Conversation shows a transcript, score curve
and potential turning points; and Insights summarizes score changes following sales moves.
Analyze accepts pasted or uploaded chats, lets users check speaker roles and select a conversation
type, and scores them using an available trained model. Live supports typed or demo conversations
and optional local speech transcription and coaching. A Help page explains the workflow and
terminology.

![System diagram showing the offline training pipeline and interactive application flow](system-diagram.svg)

![Web client and server diagram showing the browser, Vite server, Python API and ports](web-client-server.svg)

In the development setup, the browser connects to Vite on port 5173 by default. Vite serves the
React app and forwards `/api` requests to the Python API on the host's `localhost:8000`; the API
reads the local models and exported results. To connect from another computer on the same LAN,
start Vite with `npm run dev -- --host 0.0.0.0` and allow its port through the host firewall.
Vite may select a different port if 5173 is occupied; use the URL it prints. The API can remain
bound to localhost.

In the offline path, loaders standardize the datasets and remove selected outcome-revealing
fields. The pipeline trains models, scores conversation prefixes, identifies turning points and
exports results. The API serves those results to the workspace. In the interactive path, the API
applies the same scoring steps to a new chat. If an individual chat cannot be scored by a trained
model, Analyze can show a clearly labeled browser-based keyword preview instead; it is not a
trained-model prediction.

Live can transcribe audio locally and rescore the transcript as it grows. Its coaching playbook
uses associations between observed sales moves and later model-score changes, with examples and
uncertainty information. Those associations are not causal evidence. Live coaching has not been
validated in a real sales call; its playbook uses validation and test conversation exports, so
the outcome-prediction test results below are not an independent evaluation of the coaching
recommendations. See the [product explainer](../../inclination_score/PROJECT_EXPLAINER.md) and
[Live documentation](../../inclination_score/LIVE_README.md).

## 3. NLP method and evaluation

**Data and split.** The project uses three datasets, none of which is a public set of real
sales chats with verified purchase labels:

| Dataset | Conversations | Positive outcome | Train / validation / test |
|---|---:|---|---:|
| CraigslistBargains | 6,331 | Accepted deal in a real negotiation | 4,431 / 949 / 951 |
| Persuasion for Good | 1,017 | Actual donation above $0 in a real persuasion conversation | 711 / 153 / 153 |
| SaaS Sales Conversations | 20,000 | Positive outcome in a synthetic sales conversation | 14,000 / 3,000 / 3,000 |

Splits are approximately 70/15/15, stratified by outcome with seed 42. The unit of splitting is
the whole conversation: all prefixes of a conversation remain in one split. Validation data is
used for calibration and the held-out test split for the reported outcome metrics. The SaaS
dataset is synthetic, while bargaining and charitable persuasion are only proxies for sales.
Details and source links are in the [data notes](../../inclination_score/data/README.md).

**Method.** Each conversation is divided into prefixes, and each prefix receives the final
conversation outcome as its training label. Prefixes from a conversation are weighted so longer
conversations do not dominate. The v1 model uses logistic regression with rule-based customer
cues, agent-move counts and TF-IDF features from customer text. Scores are calibrated on the
validation set. The project also implements a fine-tuned `distilroberta-base` transformer (v3).

![V1 and V3 model architecture, from conversation prefixes to calibrated per-turn scores](model-architecture.svg)

The diagram shows alternative model paths, not an ensemble. V1 combines cue counts and customer
text features; v3 tokenizes role-marked conversation text and keeps the most recent content
within its 512-token limit. Each model is trained separately for each dataset and calibrated
using validation data.

To reduce leakage, structured offer, accept, reject and quit events and text after acceptance or
quitting are removed from Craigslist inputs. Donation survey fields are not used as inputs, and
generated outcome-related annotations and system messages are removed from the synthetic data.
Text typed by participants before the outcome is retained, so late messages can still make an
outcome easier to infer. Predictions at a given turn use only the conversation up to that turn.

**Held-out results.** ROC AUC measures how often a randomly selected positive outcome ranks
above a randomly selected negative one; 0.5 represents chance ranking. Brier score measures
mean squared probability error, where lower is better. The Brier baseline predicts the test
set's observed base rate for every conversation. Because that rate is calculated from test
labels, it is a retrospective reference, not a deployable baseline.

| Test dataset | Model | n | Base rate | ROC AUC (95% CI) | PR AUC | Brier | Baseline Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CraigslistBargains | v1 | 951 | 77.3% | 0.827 (0.794-0.859) | 0.930 | 0.152 | 0.176 | 0.094 |
| CraigslistBargains | v3 | 951 | 77.3% | 0.908 (0.887-0.929) | 0.965 | 0.129 | 0.176 | 0.110 |
| Persuasion for Good | v1 | 153 | 53.6% | 0.616 (0.527-0.701) | 0.636 | 0.247 | 0.249 | 0.074 |
| Persuasion for Good | v3 | 153 | 53.6% | 0.609 (0.514-0.693) | 0.672 | 0.252 | 0.249 | 0.130 |
| SaaS, synthetic | v1 | 3,000 | 49.9% | 0.778 (0.762-0.793) | 0.760 | 0.202 | 0.250 | 0.079 |
| SaaS, synthetic | v3 | 3,000 | 49.9% | 0.599 (0.580-0.617) | 0.572 | 0.243 | 0.250 | 0.031 |

These are final-turn test scores, not evidence that the model works equally well early or in
real sales. V3 ranked better than v1 on Craigslist, similarly on Persuasion for Good, and worse
on synthetic SaaS. At halfway through conversations, v1 ROC AUC was 0.732, 0.605 and 0.613
respectively; v3 was 0.741, 0.501 and 0.571.
For ranking, precision among the top 10 test leads was 99%, 70% and 98%, and among the top
20 was 98%, 70% and 96%, respectively. Ties at the cutoff were handled using the tied group's
expected conversion rate. PR AUC measures precision-recall performance; ECE summarizes
calibration error. The high Craigslist base rate (77.3%) and synthetic nature of SaaS are
important context for those figures.

The evaluation also checks explanation faithfulness by removing the identified trigger message
and rescoring, compared with removing a random other message. The mean score changes for the
trigger for v1 were 6.6, 6.2 and 5.7 times the random-turn changes across the three datasets. This
shows sensitivity to the selected message, not that the explanation correctly captures a real
customer's reasoning. The Gemini cue tagger and v2 LLM rubric were not evaluated in the
existing report.

**Where it fails.** On 60 annotated test conversations, v1 matched the human annotator's
direction of score change on 41.4% of 382 eligible turns, worse than always predicting
“same” at 57.9%. Turning-point F1 against that annotator was 0.17 for the score-change method
and 0.34 for the change-point method, with a match allowed within one turn. There was one human
annotator and one LLM annotator, not two independent humans. Cross-domain v1 ROC AUC ranged
from 0.520 to 0.595 off the training dataset, near chance in several cases. The evaluation also
contains 99% Craigslist predictions for conversations that did not convert. The system can
rank held-out outcomes in-domain, but its individual movements and confident predictions should
not be treated as reliable readings of intent. The original
[evaluation report](../../inclination_score/eval/report.md) remains unchanged and retains the
full tables, calibration figures, annotation results, cross-domain matrix and case studies.

## 4. User evidence

Two participants outside the project team tried the running web product in moderated sessions.
The [first session](../../user_evidence/2026-11-14_user1/notes.md) was on November 14, 2026; the
[second](../../user_evidence/2026-11-26_user2/notes.md) was on November 26. The notes were
reconstructed from recordings or transcripts; the exact tested commits are not recorded.

- Both participants selected highly scored leads but had difficulty interpreting scores. In the
  second session, 906 of 951 leads appeared Hot in the selected Craigslist view, limiting the
  usefulness of that status for prioritization.
- Both encountered difficulty with Analyze. The first participant was directed to the page and
  was unsure how to interpret the result; the second did not complete the scoring task.
- Both saw an empty “What hurts” panel. The second participant found a helpful move but did not
  identify a confirmed harmful move. Both also reported slow interactions.
- The second participant described interest falling and recovering in the Live demo. This was
  qualitative feedback on a demo, not evidence that coaching improves a real call.

**Change made:** the team added a Help screen after the user tests. It gives
an Analyze walkthrough, explains scores and statuses, and provides a searchable glossary. This
directly addresses the observed confusion about navigation and interpretation. The records do
not establish that it resolved those problems: there is no verified post-change retest.
Explaining the empty Insights state, measuring latency and testing with sales practitioners
remain follow-up work. The cause of the reported slowness has not been measured. Neither session
establishes a formal task success rate or measured task times; the second participant had no
sales experience.

## 5. Ethics and limitations

**Data rights.** The project identifies its sources in the data notes, but source availability
does not establish permission for every use. Synthetic conversations are not real customer evidence;
real negotiation and donation conversations were collected for different contexts.

**Privacy.** Conversation text and call audio can contain sensitive customer information.
Analyze documentation states that uploaded chats are not saved by the scoring feature, and Live
documentation states that audio and transcripts remain in the browser and local data server
unless the user downloads a transcript. These are feature-level statements, not an assurance
about browser storage, server logs, network exposure or third-party infrastructure. Session records use anonymous participant IDs; recordings must
be reviewed for consent and personal information before sharing. Minimize and redact data,
restrict access, and establish retention and deletion procedures.

**Bias and generalization.** The real datasets represent bargaining and charitable persuasion,
not the full diversity of sales contexts; the SaaS data is generated. Language, dialect,
negotiation style, sector and customer population may affect both keyword cues and scores.
No demographic fairness evaluation is established here. Weak cross-domain performance and
class imbalance make it unsafe to assume equal accuracy or calibrated probabilities for new
users and settings.

**When the model is wrong.** A low score can cause a worthwhile lead to be ignored; a high score
can waste attention or encourage undue pressure. Wrong turning points can mislead coaching or
employee evaluation. Keep a person responsible for decisions, show the underlying transcript
and model limitations, allow users to disagree, and do not use scores as the sole basis for
customer treatment or employee assessment. Validate on consented, representative real-world
data and monitor errors and subgroup performance before operational use.
