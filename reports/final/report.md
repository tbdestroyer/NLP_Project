# Inclination Score: Project Report

**ScholarShell:** Taner Bulbul, Ayesha Khan, Shantanu Ramavat, Namratha Jeetendra,
and Vaibhav Devarapalli

**Course:** DATA/MSML 641, Fall 2026

**Code:** [NLP_Project](https://github.com/tbdestroyer/NLP_Project)

## 1. Problem and users

Sales teams must decide which conversations deserve follow-up and which parts of their scripts
may be helping or hurting. A conversation can contain a price objection, a question or a change
in tone that is easy to miss across many leads. The intended users are sales representatives and
managers who review conversations, prioritize outreach and reflect on sales practices. The primary
user is a manager reviewing many open chats; a representative improving their own approach is a
secondary user.

Without this product, a representative or manager must read conversations and rely on individual
judgment, notes or existing lead-management practices to choose whom to contact and what to
review. Existing customer relationship management and conversation-intelligence products also
support lead management or call review; their features and scoring methods vary.

Inclination Score is a decision-support prototype, not a way to know a customer's intentions.
Its central question is whether conversation history can help rank outcomes and highlight moments
for a person to examine. A score is not a guarantee of purchase, and a suggested sales move is
not proof that the move causes a customer to buy. The value proposition is to make conversation
evidence easier to inspect: show a score after each message and draw attention to large changes,
rather than expecting a manager to find every potentially relevant moment manually.

## 2. Product

The product combines an NLP pipeline, a Python data API and a React web workspace. Pipeline
and Leads present scored conversations and statuses; Conversation shows a transcript, score curve
and potential turning points; and Insights summarizes score changes following sales moves.
Analyze accepts pasted or uploaded chats, lets users check speaker roles and select a conversation
type, and scores them using an available trained model; a batch can contain up to 300 conversations.
Live supports typed or demo conversations
and optional local speech transcription and coaching. A Help page explains the workflow and
terminology. The internal annotation tool was used to label the conversations discussed in
Section 3.

![System diagram showing the offline pipeline, data server and browser workspace](system-diagram.png)

*Figure 1. End-to-end system. The offline pipeline trains models and writes results to `outputs/`.
The data server reads those results and uses trained models to score new chats and Live transcripts.*

Pipeline and Leads group conversations into Hot, Rising, Stalled and Cooling statuses. Hot means a score of at least 70%; the remaining labels reflect recent trends.
Conversation displays the transcript, tagged cues, score curve and potential turning points. A
turning point can show its trigger, the previous agent message and the effect of removing the
trigger; a replay control shows the chat at an earlier turn. Insights aggregates score changes
after agent moves with uncertainty intervals. For example, an existing v1 analysis of the synthetic
SaaS test set found that the customer's score fell by about 2 points on average after an agent
stated a price, with a decrease 58% of the time. This is a score association, not a measured
causal effect on purchases.

![Six screenshots of the product: leads, conversation, insights, analyze, and live coaching](product-screenshots.jpg)

*Figure 2. Product screenshots (a) Leads, (b) a conversation and
its score curve, (c) Insights, (d) Analyze, and (e-f) the Live demo and coaching panel. These are
historical screenshots using the synthetic SaaS data and v1; displayed scores are examples, not
evidence of performance on real sales calls.*

In the development setup, the browser connects to Vite on port 5173 by default. Vite serves the
React app and forwards `/api` requests to the Python API on the host's `localhost:8000`; the API
reads the local models and exported results. To connect from another computer on the same LAN,
start Vite with `npm run dev -- --host 0.0.0.0` and allow its port through the host firewall.
Vite may select a different port if 5173 is occupied; use the URL it prints. The API can remain
bound to localhost.

![Web client and server diagram showing the browser, Vite server, Python API and ports](web-client-server.svg)

*Figure 3. Web client and server request flow in the development setup.*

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
recommendations. The Live documentation describes locally run Whisper transcription, a typed
mode and a 14-line demo; suggested lines are templates, not live LLM output. It reports approximate
model update times of 0.05 seconds for v1 and a few seconds for v3 on its development setup;
these are not measurements of end-to-end user-perceived latency. The documented automated tests
include a check that changing later messages does not change earlier scores. See the
[product explainer](../../inclination_score/PROJECT_EXPLAINER.md) and
[Live documentation](../../inclination_score/LIVE_README.md).

## 3. NLP method and evaluation

**Data and split.** The project uses three datasets, none of which is a public set of real
sales chats with verified purchase labels:

| Dataset | Customer / agent | Conversations | Positive outcome | Train / validation / test |
|---|---|---:|---|---:|
| CraigslistBargains | Buyer / seller | 6,331 | Accepted deal in a real negotiation | 4,431 / 949 / 951 |
| Persuasion for Good | Persuadee / persuader | 1,017 | Actual donation above $0 in a real persuasion conversation | 711 / 153 / 153 |
| SaaS Sales Conversations | Customer / sales rep | 20,000 | Positive outcome in a synthetic sales conversation | 14,000 / 3,000 / 3,000 |

Splits are approximately 70/15/15, stratified by outcome with seed 42. The unit of splitting is
the whole conversation: all prefixes of a conversation remain in one split. Validation data is
used for calibration and the held-out test split for the reported outcome metrics. The SaaS
dataset is synthetic, while bargaining and charitable persuasion are only proxies for sales.
The SaaS sample was drawn from 100,000 generated conversations; the Craigslist count excludes
conversations left with fewer than two usable messages after filtering.
Details and source links are in the [data notes](../../inclination_score/data/README.md).

**Method.** Each conversation is divided into prefixes, and each prefix receives the final
conversation outcome as its training label. Prefixes from a conversation are weighted so longer
conversations do not dominate. The v1 model uses logistic regression with rule-based customer
cues, agent-move counts and TF-IDF features from customer text. Scores are calibrated on the
validation set. The project also implements a fine-tuned `distilroberta-base` transformer (v3).
The cue tagger uses 12 customer cues and 10 agent moves, including price objections, questions,
commitments and stated prices. V1 is an interpretable model baseline for v3. The planned
ModernBERT model did not fit the original 4 GB GPU; the smaller transformer was used instead.
For SaaS, v3 trained on 4,000 of the 14,000 training conversations, rather than the full
training split.

![V1 and V3 model architecture, from conversation prefixes to calibrated per-turn scores](model-architecture.svg)

*Figure 4. V1 and V3 model architecture.*

Figure 4 shows alternative model paths, not an ensemble. V1 combines cue counts and customer
text features; v3 tokenizes role-marked conversation text and keeps the most recent content
within its 512-token limit. Each model is trained separately for each dataset and calibrated
using validation data, using isotonic regression or Platt scaling when the validation set is
small. A simple turning-point method marks a change of at least 0.15 in one turn; a second uses
PELT change-point detection.

To reduce leakage, structured offer, accept, reject and quit events and text after acceptance or
quitting are removed from Craigslist inputs. Donation survey fields are not used as inputs, and
generated outcome-related annotations and system messages are removed from the synthetic data.
Text typed by participants before the outcome is retained, so late messages can still make an
outcome easier to infer. Predictions at a given turn use only the conversation up to that turn.

**Held-out results.** ROC AUC measures how often a randomly selected positive outcome ranks
above a randomly selected negative one; 0.5 represents chance ranking. Brier score measures
mean squared probability error, where lower is better. The Brier baseline predicts the test
set's observed base rate for every conversation. Because that rate is calculated from test
labels, it is a retrospective reference, not a deployable baseline. A constant majority-class
score has ROC AUC 0.5 and PR AUC equal to the positive base rate. The table uses the latest
checked-in [evaluation report](../../inclination_score/eval/report.md); the current
`metrics.json` contains v1 results but not the v3 results in that report, so the v3 figures are
reported results from the earlier evaluation, not independently regenerated here.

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
on synthetic SaaS. PR AUC measures precision-recall performance; ECE summarizes calibration error.
The high Craigslist base rate (77.3%) and synthetic nature of SaaS are important context.

**Early prediction and lead ranking.** The following test results come from the
[evaluation report](../../inclination_score/eval/report.md). Halfway ROC AUC uses scores at
50% of each conversation's turns. Precision at 10 and 20 is the share of the highest-ranked
conversations, using final-turn scores, with positive outcomes. Ties at a cutoff are handled
using the tied group's expected conversion rate rather than an arbitrary ordering.

| Test dataset | Model | ROC AUC halfway | Precision at 10 | Precision at 20 |
|---|---|---:|---:|---:|
| CraigslistBargains | v1 | 0.732 | 99% | 98% |
| CraigslistBargains | v3 | 0.741 | 100% | 100% |
| Persuasion for Good | v1 | 0.605 | 70% | 70% |
| Persuasion for Good | v3 | 0.501 | 80% | 80% |
| SaaS, synthetic | v1 | 0.613 | 98% | 96% |
| SaaS, synthetic | v3 | 0.571 | 76% | 77% |

The Analyze page selects an available model using the reported test AUC for that conversation
type; Live defaults to v1 for speed. Selecting a model using the same test results means those
results are not an independent estimate of the performance of that selection procedure.

The evaluation also checks explanation faithfulness by removing the identified trigger message
and rescoring, compared with removing a random other message. The mean score changes for the
trigger for v1 were 6.6, 6.2 and 5.7 times the random-turn changes across the three datasets. This
shows sensitivity to the selected message, not that the explanation correctly captures a real
customer's reasoning. The Gemini cue tagger and v2 LLM rubric were not evaluated in the
existing report.

**Where it fails.** On 60 annotated test conversations, v1 matched the human annotator's
direction of score change on 41.4% of 382 eligible turns, worse than always predicting
“same” at 57.9%; v3 achieved 53.9%, also below that baseline. Turning-point F1 against that
annotator was 0.17 for the v1 score-change method
and 0.34 for the change-point method, with a match allowed within one turn. There was one human
annotator and one LLM annotator, not two independent humans. The two agreed on 65.6% of
directions (Cohen's kappa 0.424), but turning-point kappa was 0.105. Cross-domain ROC AUC
ranged from 0.520 to 0.595 for v1 and 0.490 to 0.633 for v3 off the training dataset, near
chance in several cases. The evaluation includes a Craigslist conversation scored 96% by v3
that did not lead to a deal, and a synthetic SaaS conversation scored 1% by v1 that did convert.
The system can
rank held-out outcomes in-domain, but its individual movements and confident predictions should
not be treated as reliable readings of intent. The original
[evaluation report](../../inclination_score/eval/report.md) remains unchanged and retains the
full tables, calibration figures, annotation results, cross-domain matrix and case studies.

## 4. User evidence

Two participants outside the project team tried the running web product in moderated sessions.
The [first session](../../user_evidence/2026-11-14_user1/notes.md) was on November 14, 2026; the
[second](../../user_evidence/2026-11-26_user2/notes.md) was on November 26. The notes were
reconstructed from recordings or transcripts; the exact tested commits are not recorded.

| Task | First participant | Second participant |
|---|---|---|
| Prioritize leads | Picked the top three using high percentages. | Chose Hot/99% leads but did not understand the percentage; 906 of 951 leads appeared Hot in the Craigslist view. |
| Find a drop | Identified a price objection at turn five. | Pointed to a buyer turn; the notes do not independently establish a correct curve identification. |
| Score a new chat | Needed direction to Analyze and was unsure how to interpret the result. | Asked where to enter the chat and did not complete scoring. |
| Find helpful and harmful moves | Found helpful moves; “What hurts” was empty. | Found a helpful move but did not identify a confirmed harmful move; the panel was empty. |
| Try Live | Played the demo after guidance and was unsure how it would be used in real life. | Described interest falling and recovering in the demo; no real call or coaching decision was tested. |

Both participants reported slow interactions. The first also reported trouble scrolling.
Guidance was given during some tasks, and the second session involved repeated or rephrased
prompting. The observations about the empty panel apply to the views tested, not all datasets:
the synthetic SaaS Insights screenshot in Figure 2 shows moves associated with score decreases.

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
real negotiation and donation conversations were collected for different contexts. License search showed Apache 2.0 for the donation and SaaS sources, and an unknown data licence for
CraigslistBargains. A software licence alone does not establish
rights to the underlying data.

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
The English keyword rules can miss paraphrases or misread slang and non-native speech; a short
reply may be tagged as disengagement even when the customer is interested.
No demographic fairness evaluation is established here. Weak cross-domain performance and
class imbalance make it unsafe to assume equal accuracy or calibrated probabilities for new
users and settings.

**When the model is wrong.** A low score can cause a worthwhile lead to be ignored; a high score
can waste attention or encourage undue pressure. Wrong turning points can mislead coaching or
employee evaluation. Keep a person responsible for decisions, show the underlying transcript
and model limitations, allow users to disagree, and do not use scores as the sole basis for
customer treatment or employee assessment. Validate on consented, representative real-world
data and monitor errors and subgroup performance before operational use.
