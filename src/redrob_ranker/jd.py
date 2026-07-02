"""
Structured representation of the Redrob AI job description.

We deliberately do NOT just hand the raw JD text to a black-box similarity
function and call it a day. The JD explicitly warns that keyword-matching
is the wrong answer ("the right answer is not: find candidates whose skills
section contains the most AI keywords"). So we parse the JD once, by hand,
into the same kind of structured, weighted criteria a thoughtful recruiter
would build after actually reading it -- and we keep the raw text too, for
the semantic-similarity layer that catches things the rules miss.
"""

from __future__ import annotations
from dataclasses import dataclass, field


JD_RAW_TEXT = """
Redrob AI (Series A AI-native talent intelligence platform) is hiring a senior
engineer to own the intelligence layer of the product: the ranking, retrieval
and matching systems that decide what recruiters see when they search for
candidates and what candidates see when they search for roles. The work spans
embeddings, hybrid retrieval, dense and sparse search, learning-to-rank,
LLM-based re-ranking, and evaluation infrastructure (offline benchmarks,
online A/B testing, recruiter feedback loops). The ideal candidate has
production experience with embeddings-based retrieval systems and vector
databases or hybrid search infrastructure, deployed to real users, has
handled embedding drift, index refresh and retrieval-quality regressions in
production, writes strong Python, and has hands-on experience designing
evaluation frameworks for ranking systems (NDCG, MRR, MAP, offline-to-online
correlation, A/B test interpretation). Nice-to-haves: LLM fine-tuning
(LoRA/QLoRA/PEFT), learning-to-rank models (XGBoost or neural), prior
HR-tech / recruiting-tech / marketplace experience, distributed systems or
large-scale inference optimization, open-source contributions. This is a
hands-on IC role: the person ships code, not just architecture documents.
6-8 years total experience with 4-5 years in applied ML/AI at product
companies is the sweet spot, though the range 5-9 is a guideline not a hard
cutoff. Location: Pune or Noida preferred; Hyderabad, Mumbai, Bangalore and
Delhi NCR candidates are welcome; outside India is case-by-case and Redrob
does not sponsor work visas. Sub-30-day notice preferred; 30+ days still in
scope but with a higher bar. Culture fit: async-first written communication,
fast open disagreement, comfort with an unstable/changing codebase, and a
strong preference for shipping a working v1 over a theoretically perfect v2.
"""

# Must-have technical surface: presence/depth of these is the strongest signal.
MUST_HAVE_SKILLS = {
    "embeddings": ["embedding", "embeddings", "sentence-transformer", "sentence transformers",
                   "bge", "e5", "dense retrieval", "dense vector"],
    "vector_search": ["vector database", "vector db", "pinecone", "weaviate", "qdrant",
                       "milvus", "opensearch", "elasticsearch", "faiss", "hybrid search",
                       "hybrid retrieval", "bm25"],
    "python": ["python"],
    "eval_frameworks": ["ndcg", "mrr", "map", "a/b test", "ab test", "offline-to-online",
                         "offline to online", "evaluation framework", "precision@", "recall@"],
}

NICE_TO_HAVE_SKILLS = {
    "llm_finetuning": ["lora", "qlora", "peft", "fine-tuning llms", "fine-tune", "finetun"],
    "learning_to_rank": ["learning-to-rank", "learning to rank", "ltr", "xgboost", "lambdamart"],
    "hr_tech": ["hr-tech", "hr tech", "recruiting tech", "marketplace", "talent intelligence",
                "candidate-jd matching", "candidate matching"],
    "distributed_systems": ["distributed systems", "large-scale inference", "inference optimization",
                             "sharding", "horizontal scaling", "kubernetes", "kafka"],
    "open_source": ["open-source", "open source", "github.com", "published a paper", "gave a talk",
                     "conference talk", "oss contribut"],
}

# Titles that plausibly touch the intelligence-layer work described in the JD.
RELEVANT_TITLE_KEYWORDS = [
    "ml engineer", "machine learning engineer", "ai engineer", "ai research",
    "applied scientist", "applied ml", "data scientist", "nlp engineer",
    "research scientist", "ai specialist", "software engineer (ml)",
    "software engineer, ml", "search engineer", "search relevance",
    "recommender", "recommendation", "ranking engineer", "retrieval engineer",
    "information retrieval", "backend engineer", "software engineer",
    "senior software engineer", "staff software engineer", "principal engineer",
    "data engineer", "platform engineer",
]

# Titles that are near-certainly irrelevant to an ML/AI IC role, regardless of
# how many "AI" keywords appear in their skills list (the keyword-stuffer trap).
IRRELEVANT_TITLE_KEYWORDS = [
    "hr manager", "hr business partner", "recruiter", "talent acquisition",
    "content writer", "copywriter", "sales executive", "sales manager",
    "account executive", "customer support", "customer success",
    "accountant", "finance manager", "civil engineer", "mechanical engineer",
    "electrical engineer", "graphic designer", "ui/ux designer", "interior designer",
    "operations manager", "project manager", "product manager", "marketing manager",
    "digital marketing", "seo specialist", "business analyst", "office manager",
    "administrative", "receptionist", "warehouse", "logistics", "legal counsel",
    "paralegal", "nurse", "doctor", "teacher", "professor emeritus",
    "chef", "pilot", "electrician", "plumber", "driver",
]

# Company-name substrings treated as "pure IT services / consulting" for the
# "consulting-only entire career" disqualifier.
CONSULTING_FIRMS = [
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis", "l&t infotech",
    "ltimindtree",
]

# Substrings indicating pure research / academia with no shipped product.
PURE_RESEARCH_KEYWORDS = [
    "research lab", "phd research", "postdoctoral", "postdoc", "academic researcher",
    "research institute", "research fellow", "university research",
]

# Substrings indicating hands-on production / shipping, used both as a
# positive signal and to rebut the "pure research" disqualifier.
PRODUCTION_EVIDENCE_KEYWORDS = [
    "shipped", "production", "live a/b test", "real users", "deployed to",
    "scale", "millions of queries", "billions of documents", "in production",
    "rolled out", "launched",
]

# CV / speech / robotics without NLP/IR -- role needs NLP/IR fundamentals.
CV_SPEECH_ROBOTICS_KEYWORDS = ["computer vision", "image classification", "object detection",
                               "speech recognition", "tts", "robotics", "slam", "gans",
                               "autonomous", "lidar"]
NLP_IR_KEYWORDS = ["nlp", "natural language", "retrieval", "ranking", "search",
                   "information retrieval", "embedding", "llm", "rag", "text classification"]

# Recent (framework-only) AI dabbling, the "LangChain wrapper" trap.
FRAMEWORK_ONLY_KEYWORDS = ["langchain", "llamaindex", "llama-index", "openai api", "call openai",
                            "wrapper around openai", "chatgpt wrapper", "prompt engineering only"]

PREFERRED_LOCATIONS = {"pune", "noida"}
WELCOME_LOCATIONS = {"hyderabad", "mumbai", "bangalore", "bengaluru", "delhi", "gurgaon",
                      "gurugram", "greater noida", "faridabad", "ghaziabad"}

EXPERIENCE_SWEET_SPOT = (6.0, 8.0)   # years
EXPERIENCE_ACCEPTABLE = (5.0, 9.0)


@dataclass
class JobDescription:
    raw_text: str = JD_RAW_TEXT
    must_have: dict = field(default_factory=lambda: MUST_HAVE_SKILLS)
    nice_to_have: dict = field(default_factory=lambda: NICE_TO_HAVE_SKILLS)


JD = JobDescription()
