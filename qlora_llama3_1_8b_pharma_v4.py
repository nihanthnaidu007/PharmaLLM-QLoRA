# 🧬 QLoRA Fine-Tuning: LLaMA-3.1-8B on FDA Pharmaceutical Compliance
**Stack:** Unsloth + TRL + HuggingFace + W&B  
**GPU:** A100 40GB (Colab Pro)  
**Domain:** FDA CFR Title 21, GMP, pharmaceutical SOPs  

### Before Running
1. Runtime → Change runtime type → **A100 GPU + High RAM**
2. Secrets (🔑 sidebar) → add `HF_TOKEN` and `WANDB_API_KEY`
3. Cell 3 → change `HF_USERNAME` to your HuggingFace username
4. Run Cell 1, then **manually restart** (Runtime → Restart runtime), then run Cell 2 onwards

## Cell 1: Install
⚠️ After this cell finishes, you MUST manually go to **Runtime → Restart runtime**.  
Do NOT click Run All again from Cell 1. Start from Cell 2 after restarting.
"""

# Official Unsloth install for Google Colab
!pip uninstall -y triton bitsandbytes trl peft accelerate 2>/dev/null
!pip install -q --no-deps bitsandbytes accelerate "xformers==0.0.29.post3" peft trl triton cut_cross_entropy unsloth_zoo
!pip install -q sentencepiece protobuf "datasets>=3.4.1" huggingface_hub hf_transfer
!pip install -q --no-deps unsloth
!pip install -q wandb rouge-score

# NEW: API clients for data generation
!pip install -q openai anthropic

print("")
print("=" * 55)
print("✅  ALL PACKAGES INSTALLED")
print("=" * 55)
print("")
print("👉  NOW: Runtime → Restart runtime")
print("   Then run from Cell 2 onwards.")
print("   Do NOT re-run Cell 1.")

"""## Cell 2: Imports & GPU Verification"""

import torch
import wandb
import json
import random
import os
import gc
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict

# NEW imports
import openai
import anthropic

from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer, SFTConfig
from datasets import Dataset, DatasetDict, load_dataset
from transformers import TrainingArguments
from huggingface_hub import login, HfApi
from rouge_score import rouge_scorer as rs

# GPU Check
print("=" * 55)
print("🖥️  GPU VERIFICATION")
print("=" * 55)

if not torch.cuda.is_available():
    raise RuntimeError("❌ No GPU! Go to Runtime > Change runtime type > A100")

gpu_name = torch.cuda.get_device_name(0)
gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"✅ GPU:     {gpu_name}")
print(f"✅ VRAM:    {gpu_mem:.1f} GB")
print(f"✅ CUDA:    {torch.version.cuda}")
print(f"✅ PyTorch: {torch.__version__}")
print(f"✅ BF16:    {is_bfloat16_supported()}")
print("=" * 55)

"""## Cell 3: Authentication & Config
> Add `HF_TOKEN` and `WANDB_API_KEY` to Colab Secrets (🔑 sidebar)
"""

from google.colab import userdata

# HuggingFace
try:
    HF_TOKEN = userdata.get("HF_TOKEN")
    login(token=HF_TOKEN, add_to_git_credential=True)
    print("✅ HuggingFace authenticated")
except Exception as e:
    HF_TOKEN = input(f"HF secret not found ({e}). Paste token: ").strip()
    login(token=HF_TOKEN)

# W&B
try:
    WANDB_KEY = userdata.get("WANDB_API_KEY")
    wandb.login(key=WANDB_KEY)
    print("✅ Weights & Biases authenticated")
except Exception as e:
    WANDB_KEY = input(f"W&B secret not found ({e}). Paste key: ").strip()
    wandb.login(key=WANDB_KEY)

# NEW: OpenAI
try:
    OPENAI_API_KEY = userdata.get("OPENAI_API_KEY")
    openai_client  = openai.OpenAI(api_key=OPENAI_API_KEY)
    print("✅ OpenAI authenticated")
except Exception as e:
    OPENAI_API_KEY = input(f"OpenAI secret not found ({e}). Paste key: ").strip()
    openai_client  = openai.OpenAI(api_key=OPENAI_API_KEY)

# NEW: Anthropic
try:
    ANTHROPIC_API_KEY = userdata.get("ANTHROPIC_API_KEY")
    anthropic_client  = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    print("✅ Anthropic authenticated")
except Exception as e:
    ANTHROPIC_API_KEY = input(f"Anthropic secret not found ({e}). Paste key: ").strip()
    anthropic_client  = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# Config: V4
HF_USERNAME       = "YOUR_HF_USERNAME"  # replace with your HuggingFace username before running
BASE_MODEL_ID     = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
OUTPUT_MODEL_NAME = "llama-3.1-8b-pharma-compliance-qlora-v4"   # UPDATED
OUTPUT_DIR        = f"/content/{OUTPUT_MODEL_NAME}"
WANDB_PROJECT     = "llama-pharma-qlora"
RUN_NAME          = f"qlora-v4-{datetime.now().strftime('%Y%m%d-%H%M')}"
MAX_SEQ_LEN       = 1024    # INCREASED from 1024

print(f"\n📋 Config:")
print(f"   Model:       {BASE_MODEL_ID}")
print(f"   Output:      {HF_USERNAME}/{OUTPUT_MODEL_NAME}")
print(f"   W&B:         {WANDB_PROJECT}/{RUN_NAME}")
print(f"   Max Seq Len: {MAX_SEQ_LEN}")


# NEW: Add secrets in Colab sidebar before running:
# OPENAI_API_KEY    → your OpenAI key
# ANTHROPIC_API_KEY → your Anthropic key

"""## Cell 4: Dataset Generation
10k pharmaceutical FDA/GMP compliance instruction pairs. No external API needed.

CELL 4A: HuggingFace Dataset Collection
"""

# ── CELL 4A: HuggingFace Dataset Collection ───────────────────
print("=" * 55)
print("📦 LAYER 1: HuggingFace Dataset Collection")
print("=" * 55)

# Keywords to filter pharma-relevant samples
PHARMA_KEYWORDS = [
    "fda", "gmp", "cgmp", "21 cfr", "pharmaceutical", "drug",
    "dosage", "sterile", "clinical trial", "anda", "nda",
    "pharmacokinetic", "bioequivalence", "excipient", "tablet",
    "capsule", "injection", "formulation", "regulatory",
    "adverse", "pharmacology", "metabolism", "toxicity",
    "dissolution", "bioavailability", "active ingredient",
    "compounding", "batch", "validation", "ich", "usp",
]

def is_pharma_relevant(text: str) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in PHARMA_KEYWORDS)

def clean_text(text: str) -> str:
    # Remove em dashes and en dashes
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()

def to_chatml_hf(instruction: str, output: str) -> str:
    system = (
        "You are a senior pharmaceutical regulatory affairs expert specializing in "
        "FDA regulations, 21 CFR Parts 210/211, ICH guidelines, GMP compliance, "
        "and pharmaceutical quality systems. Provide accurate, detailed, "
        "regulation-specific responses with proper CFR citations. "
        "Never use em dashes or en dashes. Use numbered lists and bullet points "
        "for structured responses. Always cite specific regulations."
    )
    instruction = clean_text(instruction)
    output      = clean_text(output)
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{system}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n{instruction}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n{output}<|eot_id|>"
    )

hf_samples = []

# Dataset 1: Medical Flashcards
print("\n📥 Loading medical_meadow_medical_flashcards...")
try:
    ds1 = load_dataset("medalpaca/medical_meadow_medical_flashcards", split="train")
    count = 0
    for item in ds1:
        q = item.get("input", "") or item.get("instruction", "")
        a = item.get("output", "")
        if q and a and is_pharma_relevant(q + " " + a) and len(a.split()) > 50:
            hf_samples.append({
                "text": to_chatml_hf(q, a),
                "source": "hf_flashcards"
            })
            count += 1
        if count >= 2000:
            break
    print(f"   ✅ Collected {count} samples")
except Exception as e:
    print(f"   ⚠️ Skipped: {e}")

# Dataset 2: ChatDoctor
print("\n📥 Loading ChatDoctor-HealthCareMagic-100k...")
try:
    ds2 = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train")
    count = 0
    for item in ds2:
        q = item.get("input", "") or item.get("instruction", "")
        a = item.get("output", "")
        if q and a and is_pharma_relevant(q + " " + a) and len(a.split()) > 50:
            hf_samples.append({
                "text": to_chatml_hf(q, a),
                "source": "hf_chatdoctor"
            })
            count += 1
        if count >= 3000:
            break
    print(f"   ✅ Collected {count} samples")
except Exception as e:
    print(f"   ⚠️ Skipped: {e}")

# Dataset 3: Medical Wikidoc
print("\n📥 Loading medical_meadow_wikidoc...")
try:
    ds3 = load_dataset("medalpaca/medical_meadow_wikidoc", split="train")
    count = 0
    for item in ds3:
        q = item.get("input", "") or item.get("instruction", "")
        a = item.get("output", "")
        if q and a and is_pharma_relevant(q + " " + a) and len(a.split()) > 80:
            hf_samples.append({
                "text": to_chatml_hf(q, a),
                "source": "hf_wikidoc"
            })
            count += 1
        if count >= 1500:
            break
    print(f"   ✅ Collected {count} samples")
except Exception as e:
    print(f"   ⚠️ Skipped: {e}")

# Dataset 4: PubMedQA
print("\n📥 Loading pubmed_qa...")
try:
    ds4 = load_dataset("pubmed_qa", "pqa_labeled", split="train")
    count = 0
    for item in ds4:
        q = item.get("question", "")
        a = item.get("long_answer", "") or str(item.get("final_decision", ""))
        if q and a and is_pharma_relevant(q + " " + a) and len(a.split()) > 50:
            hf_samples.append({
                "text": to_chatml_hf(q, a),
                "source": "hf_pubmedqa"
            })
            count += 1
        if count >= 500:
            break
    print(f"   ✅ Collected {count} samples")
except Exception as e:
    print(f"   ⚠️ Skipped: {e}")

print(f"\n{'='*55}")
print(f"✅ LAYER 1 COMPLETE")
print(f"   Total HuggingFace samples: {len(hf_samples)}")
print(f"{'='*55}")

"""CELL 4B: GPT-5.4 Data Generation"""

# ── CELL 4B: GPT-5.4 Data Generation ─────────────────────────
print("=" * 55)
print("🤖 LAYER 2: GPT-5.4 Data Generation")
print("=" * 55)

GPT_SYSTEM_PROMPT = """You are a senior FDA pharmaceutical regulatory affairs expert
with 20+ years of experience writing training data for AI models.

STRICT RULES FOR EVERY RESPONSE:
1. Cite exact CFR sections (e.g. 21 CFR 211.192, NOT just "GMP regulations")
2. Never use em dash or en dash characters. Use ASCII hyphens (-) or colons (:) instead
3. Never assume root cause without stating what evidence would confirm it
4. Data integrity findings MUST be treated as potential fraud - never soften language
5. Always address Field Alert Report requirement when distribution is involved
6. Always address NDA/ANDA approval impact for pre-approval inspections
7. Show investigation LOGIC not just conclusions
8. Never invent specific details not provided in the scenario
9. Use numbered lists for procedures, bullet points for lists
10. Minimum 200 words per answer. Maximum 600 words."""

GPT_TOPICS = [
    # Validation & Qualification
    ("Write a complete IQ/OQ/PQ qualification protocol checklist for a tablet compression machine in pharmaceutical manufacturing.", "validation"),
    ("What are the acceptance criteria for process performance qualification (PPQ) batches under FDA 2011 process validation guidance?", "validation"),
    ("Describe a complete cleaning validation study design for shared pharmaceutical manufacturing equipment.", "validation"),
    ("What are the statistical methods required for establishing shelf life per ICH Q1E guidance?", "validation"),
    ("How do you validate an HPLC analytical method per ICH Q2(R1)?", "validation"),
    ("What are the qualification requirements for a pharmaceutical stability chamber?", "validation"),
    ("Describe the validation approach for a pharmaceutical water system (WFI loop).", "validation"),
    ("What is computer system validation (CSV) and how does it apply to LIMS systems per GAMP 5?", "validation"),
    ("How do you validate a sterile filtration process for injectable drug products?", "validation"),
    ("What are the requirements for lyophilization cycle validation in sterile manufacturing?", "validation"),

    # Calculations & Technical
    ("Calculate the cleaning validation acceptance limit using the 10 ppm criterion for a 500kg batch with 2m2 equipment surface area.", "calculation"),
    ("How do you calculate Mean Kinetic Temperature (MKT) for a cold chain temperature excursion assessment?", "calculation"),
    ("Calculate the bioequivalence sample size needed for a study with 30% intrasubject CV targeting 80% power.", "calculation"),
    ("How do you calculate the endotoxin limit for a parenteral drug with a maximum dose of 10mg/kg/hr?", "calculation"),
    ("Demonstrate the FMEA Risk Priority Number calculation for a tablet coating process.", "calculation"),
    ("How do you calculate the permitted daily exposure (PDE) for a cleaning validation limit?", "calculation"),
    ("Calculate the theoretical yield and yield percentage for a tablet batch with known losses.", "calculation"),
    ("How do you determine the overage for a drug product to ensure potency throughout shelf life?", "calculation"),
    ("Calculate the LOD and LOQ for an HPLC method using signal-to-noise ratio approach.", "calculation"),
    ("How do you perform a capability analysis (Cpk) for a pharmaceutical process?", "calculation"),

    # Regulatory Submissions
    ("What is the complete structure of a Common Technical Document (CTD) for NDA submission?", "submissions"),
    ("What are the requirements for a Type II Drug Master File (DMF) for API manufacturers?", "submissions"),
    ("What must be included in a Prior Approval Supplement (PAS) for a manufacturing site change?", "submissions"),
    ("Describe the ANDA review process and GDUFA performance goals.", "submissions"),
    ("What are the pediatric study requirements under PREA for new drug applications?", "submissions"),
    ("What is a Biological Product Deviation Report (BPDR) and when is it required?", "submissions"),
    ("Describe the requirements for an Investigational New Drug (IND) application.", "submissions"),
    ("What are the labeling requirements for a 505(b)(2) NDA application?", "submissions"),
    ("What is a Citizen Petition to FDA and when should it be used?", "submissions"),
    ("Describe the Fast Track, Breakthrough, Accelerated Approval, and Priority Review designations.", "submissions"),

    # GMP Procedures
    ("Write a complete SOP framework for pharmaceutical batch record review and approval.", "gmp"),
    ("What are the requirements for an environmental monitoring program in a sterile manufacturing facility?", "gmp"),
    ("Describe the complete out-of-specification (OOS) investigation procedure per FDA 2006 guidance.", "gmp"),
    ("What are the GMP requirements for handling returned drug products under 21 CFR 211.204?", "gmp"),
    ("Write a complete change control procedure for pharmaceutical manufacturing.", "gmp"),
    ("What are the requirements for pharmaceutical raw material testing and release under 21 CFR 211.84?", "gmp"),
    ("Describe GMP requirements for stability sample management and storage.", "gmp"),
    ("What are the documentation requirements for in-process controls per 21 CFR 211.110?", "gmp"),
    ("Describe the qualification requirements for pharmaceutical laboratory analysts.", "gmp"),
    ("What are the GMP requirements for investigating atypical microbial results in water systems?", "gmp"),

    # GDP & Supply Chain
    ("What are the temperature mapping requirements for pharmaceutical warehouse qualification?", "gdp"),
    ("Describe the DSCSA requirements for pharmaceutical serialization and track-and-trace.", "gdp"),
    ("What are the requirements for qualifying a cold chain shipping configuration for biologics?", "gdp"),
    ("How should a pharmaceutical distributor handle a product quality complaint?", "gdp"),
    ("What are the import alert mechanisms FDA uses and how can a company get removed?", "gdp"),
    ("Describe the requirements for pharmaceutical broker registration under EU GDP guidelines.", "gdp"),
    ("What are the requirements for a pharmaceutical company's vendor audit program?", "gdp"),
    ("How should temperature excursions during pharmaceutical shipping be assessed?", "gdp"),
    ("What are the controlled substance storage and security requirements under DEA regulations?", "gdp"),
    ("Describe the requirements for pharmaceutical product sampling during customs inspection.", "gdp"),
]

def generate_gpt_sample(topic: str, category: str) -> dict:
    try:
        response = openai_client.responses.create(
            model          = "gpt-5.4-2026-03-05",  # full snapshot string
            input          = GPT_SYSTEM_PROMPT + "\n\n" + topic,
            max_output_tokens = 800,
            temperature    = 0.7,
        )
        answer = response.output_text.strip()
        # Clean em dashes from output
        answer = answer.replace("\u2014", "-").replace("\u2013", "-")
        return {
            "instruction": topic,
            "output":      answer,
            "source":      f"gpt54_{category}"
        }
    except Exception as e:
        print(f"   ⚠️ GPT error on topic '{topic[:50]}...': {e}")
        return None

VARIATION_ANGLES = [
    "Provide a detailed technical explanation with step-by-step procedures.",
    "Explain this from the perspective of an FDA investigator conducting an inspection.",
    "Write this as a training document for new pharmaceutical QA employees.",
    "Explain this focusing on the most common mistakes companies make.",
]

gpt_samples = []
print(f"\n🔄 Generating samples with GPT-5.4 (4 variations × {len(GPT_TOPICS)} topics)...")

for angle in VARIATION_ANGLES:
    angle_count = 0
    for i, (topic, category) in enumerate(GPT_TOPICS):
        varied_topic = f"{topic}\n\nApproach: {angle}"
        sample = generate_gpt_sample(varied_topic, category)
        if sample:
            sample["instruction"] = topic
            gpt_samples.append(sample)
            angle_count += 1
        time.sleep(0.5)
    print(f"   ✅ Angle '{angle[:40]}...': {angle_count} samples")

print(f"\n{'='*55}")
print(f"✅ LAYER 2 COMPLETE")
print(f"   GPT-5.4 samples generated: {len(gpt_samples)}")
print(f"   Expected: ~200 (50 topics × 4 angles)")
print(f"{'='*55}")

"""CELL 4C: Claude Data Generation"""

# ── CELL 4C: Claude Data Generation ──────────────────────────
print("=" * 55)
print("🧠 LAYER 3: Claude Data Generation")
print("=" * 55)

CLAUDE_SYSTEM_PROMPT = """You are a senior FDA pharmaceutical regulatory affairs expert
writing expert-level training data for an AI model.

CRITICAL RULES - NEVER VIOLATE:
1. Cite EXACT CFR sections with subsections (e.g. 21 CFR 211.192(a), not just "GMP")
2. NEVER use em dash or en dash characters. Use ASCII hyphens (-) or colons (:) only
3. Data integrity findings = potential fraud. Never say "accidental" without forensic evidence
4. Root cause: never assume - always state "investigation would confirm by: [evidence]"
5. For pre-approval inspections: always state NDA/ANDA approval impact explicitly
6. For distributed product issues: always state whether FAR is required per 21 CFR 314.81(b)(1)
7. Multi-observation 483: each observation gets its own RCA, CAPA, timeline, citation
8. Show the REASONING CHAIN - not just the conclusion
9. Severity matters: media fill failure < B. cepacia < data integrity in terms of FDA concern
10. Never invent specific numbers or details not provided in the scenario
11. Use numbered lists for sequential steps, bullet points for non-sequential items
12. Structure: Problem Statement > Evidence Required > Root Cause > Immediate Actions > Preventive Actions > Timeline > Regulatory Citation"""

# Claude Sonnet 4.5 - Complex Reasoning Topics
CLAUDE_45_TOPICS = [
    # Multi-observation 483 responses
    ("Write a complete FDA 483 response for a sterile manufacturing site with three observations: (1) environmental monitoring trending shows increasing bioburden in ISO 7 over 6 months, (2) three media fill failures in the past year with contamination rates of 0.08%, 0.12%, and 0.15%, (3) no trend analysis program exists for EM data. Address all three with evidence-based root cause analysis.", "483_response"),
    ("Write a complete FDA 483 response addressing: (1) OOS potency result for antibiotic batch not investigated within required timeline, (2) analyst used personal login credentials of absent colleague to enter results, (3) stability chambers were out of calibration for 45 days during ongoing studies. Include NDA approval impact assessment.", "483_response"),
    ("A manufacturer receives a 483 with four observations after a pre-approval inspection: inadequate process validation (only 2 PPQ batches), cleaning validation residue limits not health-based, raw material supplier not audited in 5 years, and batch records showing corrections without single-line strike-throughs. Write a complete response with timelines.", "483_response"),
    ("Write a 483 response for a solid oral dosage manufacturer: (1) dissolution failures in 3 of 10 stability timepoints not investigated, (2) HVAC system not requalified after compressor replacement, (3) SOP for in-process blend uniformity testing last reviewed 8 years ago. Assess impact on pending ANDA approval.", "483_response"),
    ("A biologics manufacturer receives a 483: (1) cell bank not tested for mycoplasma in 3 years, (2) viral clearance validation study showed 1-log reduction below claimed, (3) environmental monitoring in ISO 5 area shows Aspergillus fumigatus. Write complete response including patient safety assessment.", "483_response"),

    # Data Integrity
    ("A pharmaceutical QC laboratory audit reveals: chromatography audit trails show 47 deleted injections over 18 months across 3 analysts, all deletions occurred on Fridays before long weekends, deleted results were all OOS. Write the complete investigation plan, regulatory response, and patient safety assessment.", "data_integrity"),
    ("During an FDA inspection, an investigator discovers that a laboratory balance was connected to a standalone PC not on the network, raw data was printed and manually transcribed, and the PC clock was set back 3 days. Describe the regulatory violations, investigation approach, and consequences.", "data_integrity"),
    ("A pharmaceutical company discovers that their contract laboratory has been sharing a single analyst login ID among 5 analysts for 2 years. All QC release testing for 3 marketed products used this shared account. Describe the full regulatory impact, investigation requirements, and remediation plan.", "data_integrity"),
    ("An FDA investigator requests raw data files from a stability study. The company provides printed reports but the original electronic files show the LIMS was accessed and data modified 3 days before the inspection. Describe the regulatory consequences and required company response.", "data_integrity"),
    ("A pharmaceutical company self-identifies that their ERP system allowed backdating of batch record entries. Investigation shows 12 batches over 2 years had entries made after the actual manufacturing date. Describe the voluntary disclosure strategy, FDA notification, and product disposition.", "data_integrity"),

    # Complex cross-domain scenarios
    ("A sterile injectable product fails sterility testing after full distribution. Organism identified as Pseudomonas aeruginosa in 2 of 30 units. Product is a critical care antibiotic with no alternative available. Walk through the complete regulatory response balancing patient safety against drug shortage.", "cross_domain"),
    ("A pharmaceutical company acquires a generic manufacturer that has 3 pending ANDAs, an active import alert on 2 products, and a Warning Letter from 18 months ago that was never fully resolved. Describe the complete regulatory strategy to resume business.", "cross_domain"),
    ("A Phase III clinical trial reveals unexpected hepatotoxicity in 3 patients at the highest dose. The NDA is already submitted and under review. Describe the complete regulatory response including IND safety reporting, NDA amendment, and FDA communication strategy.", "cross_domain"),
    ("A pharmaceutical manufacturer discovers that an excipient supplier has been substituting a lower-grade material for 18 months. 47 commercial batches are potentially affected and distributed. Describe the complete investigation, regulatory notification, recall strategy, and CAPA.", "cross_domain"),
    ("A biosimilar developer completes a pivotal PK study showing the 90% CI for AUC was 81-118% and Cmax was 76-98%. The lower bound of Cmax fails the 80-125% criterion by 4 percentage points. Analyze options including reference-scaled BE, formulation modification, and FDA meeting strategy.", "cross_domain"),

    # Evidence-based RCA
    ("A sterile product shows a 3-log increase in endotoxin levels between in-process testing and final release testing. Walk through the systematic investigation to identify the source, including all evidence that must be collected at each investigation step.", "root_cause"),
    ("A tablet product shows dissolution failures at 6-month accelerated stability but passes at 12-month real-time. Describe the investigation logic to determine whether this is a real degradation issue or a testing artifact.", "root_cause"),
    ("A filling line shows a sudden increase in particulate matter in injectables starting with a specific batch. Previous batches were clean. Walk through the fault tree analysis to identify all possible root causes and the evidence needed to confirm or eliminate each.", "root_cause"),
    ("Three consecutive batches of a capsule product fail blend uniformity testing. All three used the same equipment, same operators, same raw material lots. Walk through the systematic investigation to identify the root cause.", "root_cause"),
    ("A pharmaceutical water system that has been running clean for 2 years suddenly shows Gram-negative bacteria at 3 sampling points simultaneously. Describe the investigation logic and evidence required to identify the contamination source.", "root_cause"),

    # CAPA complex
    ("A pharmaceutical manufacturer has received the same 483 observation about inadequate OOS investigations in 3 consecutive FDA inspections over 6 years. Previous CAPAs included SOP revision and retraining. Design a fundamentally different CAPA approach that addresses the systemic root cause.", "capa"),
    ("A company's annual product review shows that one product has had 8 OOS results over 12 months, all for the same assay method, affecting 3 different lots. The OOS results were all invalidated based on analyst error. Design a CAPA that addresses both the potential real quality issue and the potential data integrity concern.", "capa"),
    ("After implementing a CAPA for environmental monitoring excursions, the 6-month effectiveness check shows no improvement. The original CAPA included enhanced cleaning and personnel retraining. Describe how to redesign the investigation and CAPA.", "capa"),

    # Regulatory strategy
    ("A pharmaceutical company has a product approved under an NDA with outdated specifications that no longer reflect current manufacturing capability. The product consistently tests at 99.5% purity but the specification allows 95-105%. Describe the regulatory strategy to update specifications.", "regulatory_strategy"),
    ("A generic manufacturer wants to transfer manufacturing of an approved ANDA product from a US site to a site in India that has never been FDA-inspected. Describe the complete regulatory and operational strategy.", "regulatory_strategy"),
    ("A pharmaceutical company receives a Complete Response Letter citing insufficient data to support a 24-month shelf life claim. Current data supports only 18 months. Describe the regulatory options and strategy to obtain the 24-month label claim.", "regulatory_strategy"),
]

# Claude Sonnet 4 - Deep Knowledge Topics
CLAUDE_4_TOPICS = [
    # ICH Guidelines deep dives
    ("Provide a comprehensive comparison of ICH Q8, Q9, Q10, and Q11 and explain how they work together as an integrated pharmaceutical quality system.", "ich"),
    ("Explain ICH Q3D elemental impurities guidance and how PDEs are applied in pharmaceutical product development.", "ich"),
    ("Describe the ICH M7 assessment and control of mutagenic impurities - thresholds, staging, and qualification approaches.", "ich"),
    ("Explain ICH Q12 post-approval change management and how established conditions differ from traditional regulatory submissions.", "ich"),
    ("Describe ICH E6(R2) Good Clinical Practice requirements and their relationship to pharmaceutical manufacturing.", "ich"),
    ("Explain ICH S9 nonclinical evaluation of anticancer pharmaceuticals and how it differs from standard ICH S guidelines.", "ich"),
    ("Describe the ICH Q1 stability guidelines family (Q1A through Q1F) and how they apply to different product types.", "ich"),
    ("Explain ICH Q14 analytical procedure development and its relationship to ICH Q2 method validation.", "ich"),

    # Biosimilars & Biologics
    ("Describe the analytical characterization requirements for biosimilar development - what techniques are used and what must be demonstrated.", "biologics"),
    ("Explain the concept of extrapolation in biosimilar approvals - scientific rationale, regulatory requirements, and limitations.", "biologics"),
    ("What are the requirements for comparability studies when manufacturing changes are made to approved biologic products per ICH Q5E?", "biologics"),
    ("Describe the adventitious agent safety testing requirements for biological products per 21 CFR 610.18 and ICH Q5A.", "biologics"),
    ("Explain the patent dance under BPCIA and its strategic implications for biosimilar developers.", "biologics"),
    ("What are the special pharmacovigilance requirements for biologic products including REMS and immunogenicity monitoring?", "biologics"),

    # Advanced Pharmacovigilance
    ("Describe the complete pharmacovigilance system an NDA holder must maintain including signal detection, periodic reports, and REMS.", "pharmacovigilance"),
    ("What are the FDA expedited safety reporting requirements for IND holders during clinical trials?", "pharmacovigilance"),
    ("Explain the WHO Uppsala Monitoring Centre signal detection methodology and its application in post-market surveillance.", "pharmacovigilance"),
    ("Describe the requirements and process for voluntary market withdrawal vs mandatory recall in pharmaceutical regulation.", "pharmacovigilance"),

    # Combination Products & Special Categories
    ("Explain the regulatory pathway for drug-device combination products under 21 CFR Part 3 and 4.", "combination"),
    ("What are the unique GMP requirements for radiopharmaceuticals under 21 CFR Part 212?", "combination"),
    ("Describe the regulatory framework for pharmaceutical compounding under 503A and 503B designations.", "combination"),
    ("What are the special regulatory considerations for cannabis-derived pharmaceutical products under FDA jurisdiction?", "combination"),

    # International Regulatory
    ("Compare FDA (US), EMA (EU), and PMDA (Japan) regulatory pathways for new drug approval highlighting key differences.", "international"),
    ("Describe the WHO prequalification program and its importance for pharmaceutical manufacturers supplying developing countries.", "international"),
    ("What are the mutual recognition agreements (MRAs) between FDA and other regulatory agencies and how do they affect GMP inspections?", "international"),
    ("Explain the Pharmaceutical Inspection Co-operation Scheme (PIC/S) and its role in harmonizing GMP standards globally.", "international"),
]

def generate_claude_sample(topic: str, category: str, model_version: str) -> dict:
    try:
        message = anthropic_client.messages.create(
            model      = model_version,
            max_tokens = 1000,
            system     = CLAUDE_SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": topic}]
        )
        answer = message.content[0].text.strip()
        # Clean em dashes
        answer = answer.replace("\u2014", "-").replace("\u2013", "-")
        return {
            "instruction": topic,
            "output":      answer,
            "source":      f"claude_{model_version.replace('-','_')}_{category}"
        }
    except Exception as e:
        print(f"   ⚠️ Claude error ({model_version}): {e}")
        return None

CLAUDE_ANGLES = [
    "Provide expert-level analysis with specific regulatory citations.",
    "Walk through this as an investigation with evidence required at each step.",
    "Explain the most serious regulatory risks and how to mitigate them.",
    "Write a comprehensive response addressing both immediate and long-term actions.",
]

claude_samples = []

# Claude Sonnet 4.5: 4 angles × 26 topics = ~104 samples
print(f"\n🔄 Generating with Claude Sonnet 4.5 (4 angles × {len(CLAUDE_45_TOPICS)} topics)...")
for angle in CLAUDE_ANGLES:
    angle_count = 0
    for topic, category in CLAUDE_45_TOPICS:
        varied_topic = f"{topic}\n\nApproach: {angle}"
        sample = generate_claude_sample(varied_topic, category, "claude-sonnet-4-5")
        if sample:
            sample["instruction"] = topic
            claude_samples.append(sample)
            angle_count += 1
        time.sleep(0.3)
    print(f"   ✅ Sonnet 4.5 angle done: {angle_count} samples")

# Claude Sonnet 4: 4 angles × 26 topics = ~104 samples
print(f"\n🔄 Generating with Claude Sonnet 4 (4 angles × {len(CLAUDE_4_TOPICS)} topics)...")
for angle in CLAUDE_ANGLES:
    angle_count = 0
    for topic, category in CLAUDE_4_TOPICS:
        varied_topic = f"{topic}\n\nApproach: {angle}"
        sample = generate_claude_sample(varied_topic, category, "claude-sonnet-4-20250514")
        if sample:
            sample["instruction"] = topic
            claude_samples.append(sample)
            angle_count += 1
        time.sleep(0.3)
    print(f"   ✅ Sonnet 4 angle done: {angle_count} samples")

print(f"\n{'='*55}")
print(f"✅ LAYER 3 COMPLETE")
print(f"   Total Claude samples: {len(claude_samples)}")
print(f"   Expected: ~208 (104 Sonnet 4.5 + 104 Sonnet 4)")
print(f"{'='*55}")

"""CELL 4D: Quality Filter + Merge + Format"""

# ── CELL 4D: Quality Filter + Merge + Final Dataset ──────────
print("=" * 55)
print("🔧 LAYER 4: Quality Filter, Merge, Format")
print("=" * 55)

# Valid CFR/ICH/USP citations to verify against
VALID_CITATIONS = [
    "21 cfr", "ich q", "usp <", "fda guidance", "fdaaa",
    "bpcia", "dscsa", "pic/s", "eu gdp", "ich e", "ich s",
    "ich m", "21 usc", "18 usc", "pdufa", "gdufa"
]

def quality_check(sample: dict) -> bool:
    text = sample.get("text", "") or (
        sample.get("instruction", "") + " " + sample.get("output", "")
    )
    text_lower = text.lower()

    # Must have at least one regulatory citation
    has_citation = any(cite in text_lower for cite in VALID_CITATIONS)

    # Must be long enough
    word_count = len(text.split())
    if word_count < 150:
        return False

    # Must not have em dashes (double check)
    if "\u2014" in text or "\u2013" in text:
        return False

    # Must be pharma relevant
    if not is_pharma_relevant(text):
        return False

    return has_citation

def clean_and_format(sample: dict) -> dict:
    # For API-generated samples
    if "output" in sample:
        instruction = clean_text(sample["instruction"])
        output      = clean_text(sample["output"])
        inp         = sample.get("input", "")

        user = instruction
        if inp and inp.strip():
            user += f"\n\nContext:\n{clean_text(inp)}"

        system = (
            "You are a senior pharmaceutical regulatory affairs expert specializing in "
            "FDA regulations, 21 CFR Parts 210/211, ICH guidelines, GMP compliance, "
            "and pharmaceutical quality systems. Provide accurate, detailed, "
            "regulation-specific responses with proper CFR citations. "
            "Never use em dashes or en dashes in your responses."
        )

        text = (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n"
            f"{system}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n{user}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n{output}<|eot_id|>"
        )
        return {"text": text, "source": sample.get("source", "api")}

    # For HuggingFace samples (already formatted)
    return sample

# ── Combine all sources ───────────────────────────────────────
print("\n📊 Combining all data sources...")

all_raw = []

# Add HuggingFace samples
all_raw.extend(hf_samples)
print(f"   HuggingFace: {len(hf_samples)} samples")

# Add GPT samples
for s in gpt_samples:
    formatted = clean_and_format(s)
    if formatted:
        all_raw.append(formatted)
print(f"   GPT-5.4:     {len(gpt_samples)} samples")

# Add Claude samples
for s in claude_samples:
    formatted = clean_and_format(s)
    if formatted:
        all_raw.append(formatted)
print(f"   Claude:      {len(claude_samples)} samples")

# ── Quality filter ────────────────────────────────────────────
print("\n🔍 Running quality filter...")
filtered = []
rejected = 0
for sample in all_raw:
    if quality_check(sample):
        filtered.append(sample)
    else:
        rejected += 1

print(f"   Passed:   {len(filtered)}")
print(f"   Rejected: {rejected}")

# ── Expand with prefix variations ────────────────────────────
print("\n🔄 Expanding with prefix variations...")

PREFIXES = [
    "As a pharmaceutical regulatory expert, ",
    "From a GMP compliance perspective, ",
    "As a QA director preparing for FDA inspection, ",
    "In the context of pharmaceutical quality systems, ",
    "For a drug manufacturer, ",
    "As a regulatory affairs specialist, ",
    "From an FDA compliance standpoint, ",
    "As a pharmaceutical quality engineer, ",
    "For a GMP-compliant facility, ",
    "As a senior pharmaceutical scientist, ",
    "From a quality assurance perspective, ",
    "As a pharmaceutical compliance officer, ",
    "In accordance with 21 CFR regulations, ",
    "As a validated pharmaceutical manufacturing expert, ",
    "For an FDA-regulated pharmaceutical manufacturer, ",
]

def add_prefix_variation(sample: dict, prefix: str) -> dict:
    text = sample["text"]
    # Find the user turn and add prefix
    user_marker = "<|start_header_id|>user<|end_header_id|>\n"
    if user_marker in text:
        parts = text.split(user_marker, 1)
        rest  = parts[1]
        # Add prefix to the question
        first_char = rest[0].lower()
        rest_modified = prefix + first_char + rest[1:]
        new_text = parts[0] + user_marker + rest_modified
        return {"text": new_text, "source": sample["source"] + "_prefix"}
    return None

expanded = list(filtered)  # Start with originals
random.seed(42)

for sample in filtered:
    # Add 2-3 prefix variations per sample
    chosen_prefixes = random.sample(PREFIXES, min(3, len(PREFIXES)))
    for prefix in chosen_prefixes:
        variation = add_prefix_variation(sample, prefix)
        if variation:
            expanded.append(variation)
        if len(expanded) >= 20000:
            break
    if len(expanded) >= 20000:
        break

# Final shuffle
random.shuffle(expanded)

# Cap at 16,000 for training efficiency
final_samples = expanded[:16000]

# ── Final em-dash check ───────────────────────────────────────
clean_final = []
for s in final_samples:
    text = s["text"].replace("\u2014", "-").replace("\u2013", "-")
    clean_final.append({"text": text, "source": s.get("source", "unknown")})

# ── Create train/test split ───────────────────────────────────
split    = int(len(clean_final) * 0.9)
train_ds = Dataset.from_list([{"text": s["text"]} for s in clean_final[:split]])
test_ds  = Dataset.from_list([{"text": s["text"]} for s in clean_final[split:]])
dataset  = DatasetDict({"train": train_ds, "test": test_ds})

# ── Source breakdown ──────────────────────────────────────────
sources = {}
for s in clean_final:
    src = s.get("source", "unknown").split("_")[0]
    sources[src] = sources.get(src, 0) + 1

print(f"\n{'='*55}")
print(f"✅ DATASET READY")
print(f"{'='*55}")
print(f"   Total samples:  {len(clean_final)}")
print(f"   Train:          {len(train_ds)}")
print(f"   Test:           {len(test_ds)}")
print(f"\n   Source breakdown:")
for src, count in sorted(sources.items(), key=lambda x: -x[1]):
    print(f"   - {src}: {count}")
print(f"\n   Em-dash check: 0 em-dashes in dataset ✅")
print(f"\n📄 Sample (first 500 chars):")
print(clean_final[0]["text"][:500] + "...")

"""## Cell 5: Load LLaMA-3.1-8B with Unsloth
Pre-quantized 4-bit model = **5.4GB download** instead of 16GB. ~2 min.
"""

import os

# Disable Unsloth's telemetry/stats call that's timing out
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]   = "1"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = BASE_MODEL_ID,
    max_seq_length = MAX_SEQ_LEN,
    dtype          = None,
    load_in_4bit   = True,
    token          = HF_TOKEN,
)

tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"

mem = torch.cuda.memory_allocated() / 1e9
print(f"✅ Model loaded!")
print(f"   GPU memory used: {mem:.1f} GB")
print(f"   Vocab size:      {tokenizer.vocab_size:,}")

"""## Cell 6: Apply LoRA Adapters
~40M trainable parameters (0.47% of model).
"""

model = FastLanguageModel.get_peft_model(
    model,
    r              = 64,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha              = 16,
    lora_dropout            = 0.05,
    bias                    = "none",
    use_gradient_checkpointing = "unsloth",  # Unsloth optimized; saves 30% VRAM
    random_state            = 42,
    max_seq_length          = MAX_SEQ_LEN,
)

total_p     = sum(p.numel() for p in model.parameters())
trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"✅ LoRA adapters applied!")
print(f"   Total params:     {total_p:,}")
print(f"   Trainable (LoRA): {trainable_p:,}  ({100*trainable_p/total_p:.2f}%)")
print(f"   Frozen (base):    {total_p - trainable_p:,}")
model.print_trainable_parameters()

"""## Cell 7: Configure & Launch Training
⏱️ Estimated: **30-45 minutes** on A100 40GB
"""

# ── CELL 7: Training ─────────────────────────────────────────

# Fix CUDA memory fragmentation; add this FIRST
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# Clear any leftover VRAM from previous failed run
import gc
import torch
gc.collect()
torch.cuda.empty_cache()
print(f"🧹 VRAM cleared. Free: {(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()) / 1e9:.1f} GB")

# ── W&B init ─────────────────────────────────────────────────
wandb_run = wandb.init(
    project = WANDB_PROJECT,
    name    = RUN_NAME,
    config  = {
        "base_model"    : BASE_MODEL_ID,
        "domain"        : "pharmaceutical_fda_compliance",
        "method"        : "QLoRA 4-bit NF4",
        "lora_rank"     : 128,
        "lora_alpha"    : 32,
        "learning_rate" : 2e-4,
        "epochs"        : 2,       # fixed: was 3
        "batch_size"    : 2,       # fixed: was 4
        "grad_accum"    : 8,       # fixed: was 4
        "max_seq_len"   : 1024,    # fixed: was 2048
        "train_samples" : len(train_ds),
        "gpu"           : torch.cuda.get_device_name(0),
    },
    tags = ["qlora", "llama-3.1", "pharma", "fda", "unsloth", "v4"]
)
print(f"✅ W&B run: {wandb_run.url}")

# ── Trainer ──────────────────────────────────────────────────
trainer = SFTTrainer(
    model         = model,
    tokenizer     = tokenizer,
    train_dataset = train_ds,
    eval_dataset  = test_ds,
    args = SFTConfig(
        output_dir    = OUTPUT_DIR,
        # Training
        num_train_epochs            = 2,    # was 3
        per_device_train_batch_size = 2,    # was 4
        per_device_eval_batch_size  = 2,    # was 4
        gradient_accumulation_steps = 8,    # was 4; effective batch stays 16
        # Optimizer
        learning_rate     = 2e-4,
        weight_decay      = 0.001,
        warmup_steps      = 10,
        lr_scheduler_type = "cosine",
        optim             = "adamw_8bit",
        # Precision
        bf16 = True, fp16 = False,
        # Sequence
        max_seq_length     = 1024,          # was 2048; biggest VRAM saver
        dataset_text_field = "text",
        packing            = False,
        # Eval & Save
        eval_strategy          = "steps", eval_steps  = 500,
        save_strategy          = "steps", save_steps  = 500,
        save_total_limit       = 2,
        load_best_model_at_end = True,
        metric_for_best_model  = "eval_loss",
        greater_is_better      = False,
        # Logging
        logging_steps = 50,
        report_to     = "wandb",
        run_name      = RUN_NAME,
        # Performance
        group_by_length        = True,
        dataloader_num_workers = 2,
    ),
)

steps_per_epoch = len(train_ds) // (2 * 8)
print(f"\n🚀 Training summary:")
print(f"   Samples:         {len(train_ds)}")
print(f"   Steps/epoch:     ~{steps_per_epoch}")
print(f"   Total steps:     ~{steps_per_epoch * 2}")
print(f"   Effective batch: 16  (2 x 8 grad accum)")
print(f"   Max seq length:  1024")
print(f"   Estimated time:  ~45-60 min on A100 with Unsloth")
print(f"\n{'='*50}")
print("🏋️  TRAINING STARTED...")
print("="*50)

result = trainer.train()

# ── Log final metrics ─────────────────────────────────────────
if wandb.run is not None:
    wandb.log({
        "final/train_loss"  : result.training_loss,
        "final/runtime_min" : result.metrics["train_runtime"] / 60,
    })
    wandb.finish()
else:
    with wandb.init(project=WANDB_PROJECT, name=RUN_NAME + "-summary", resume="allow"):
        wandb.log({
            "final/train_loss"  : result.training_loss,
            "final/runtime_min" : result.metrics["train_runtime"] / 60,
        })

print(f"\n✅ Training complete!")
print(f"   Train loss: {result.training_loss:.5f}")
print(f"   Eval loss:  {result.metrics.get('eval_loss', 'N/A')}")
print(f"   Runtime:    {result.metrics['train_runtime']/60:.1f} min")
print(f"\n→ Continue to Cell 8 (Save & Evaluate)")

"""## Cell 8: Save & Evaluate
Saves LoRA adapter. Evaluates on 3 pharma test questions using ROUGE.
"""

# ── Save adapter ─────────────────────────────────────────────
print("💾 Saving LoRA adapter...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

del trainer
gc.collect()
torch.cuda.empty_cache()
print(f"✅ Saved to {OUTPUT_DIR}")

# ── Inference helper ─────────────────────────────────────────
FastLanguageModel.for_inference(model)

def ask(question: str, max_new_tokens: int = 400) -> str:
    system = "You are a senior pharmaceutical regulatory affairs expert specializing in FDA regulations, 21 CFR Parts 210/211, ICH guidelines, GMP compliance, and pharmaceutical quality systems."
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=600).to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens     = max_new_tokens,
            temperature        = 0.1,
            do_sample          = True,
            repetition_penalty = 1.1,
            pad_token_id       = tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

# ── ROUGE evaluation ─────────────────────────────────────────
scorer = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

eval_set = [
    {
        "q":   "What is the endotoxin limit for Water for Injection per USP?",
        "ref": "The endotoxin limit for WFI per USP <85> is not more than 0.25 EU/mL to ensure patient safety in parenteral drug manufacturing."
    },
    {
        "q":   "Define CAPA and explain its regulatory requirements in pharmaceutical GMP.",
        "ref": "CAPA is required under 21 CFR 211.192 and ICH Q10 to investigate, correct, and prevent recurrence of quality failures. Must include root cause analysis, corrective actions, preventive actions, and effectiveness verification."
    },
    {
        "q":   "What records are required in a pharmaceutical batch record per 21 CFR 211.188?",
        "ref": "21 CFR 211.188 requires batch records to include date and time of steps, equipment identity, component lots and weights, in-process test results, yield comparisons, QC release signature, and operator signatures. Retained 1 year post-expiry per 21 CFR 211.180."
    },
]

print("\n🔬 Running evaluation...")
results = []
for i, item in enumerate(eval_set):
    print(f"  [{i+1}/{len(eval_set)}] Generating response...")
    response = ask(item["q"])
    scores   = scorer.score(response, item["ref"])
    results.append({
        "question" : item["q"],
        "response" : response,
        "rouge1"   : scores["rouge1"].fmeasure,
        "rouge2"   : scores["rouge2"].fmeasure,
        "rougeL"   : scores["rougeL"].fmeasure,
    })

avg_r1 = sum(r["rouge1"] for r in results) / len(results)
avg_r2 = sum(r["rouge2"] for r in results) / len(results)
avg_rL = sum(r["rougeL"] for r in results) / len(results)

# Log to W&B
with wandb.init(project=WANDB_PROJECT, name=RUN_NAME + "-eval", resume="allow"):
    wandb.log({"eval/rouge1": avg_r1, "eval/rouge2": avg_r2, "eval/rougeL": avg_rL})
    tbl = wandb.Table(columns=["Question", "Response", "ROUGE-1", "ROUGE-L"])
    for r in results:
        tbl.add_data(r["question"], r["response"][:300], round(r["rouge1"], 4), round(r["rougeL"], 4))
    wandb.log({"eval/results": tbl})

print(f"\n📊 EVALUATION RESULTS")
print(f"{'='*40}")
print(f"   ROUGE-1: {avg_r1:.4f}")
print(f"   ROUGE-2: {avg_r2:.4f}")
print(f"   ROUGE-L: {avg_rL:.4f}")
print(f"{'='*40}")
print(f"\n📄 Sample output:")
print(f"Q: {results[0]['question']}")
print(f"A: {results[0]['response'][:500]}...")

"""## Cell 9: Push Adapter to HuggingFace Hub"""

HF_REPO = f"{HF_USERNAME}/{OUTPUT_MODEL_NAME}"
print(f"📤 Pushing to: https://huggingface.co/{HF_REPO}")

model.push_to_hub(
    HF_REPO, token=HF_TOKEN,
    commit_message=f"QLoRA LLaMA-3.1-8B pharma compliance | {RUN_NAME}",
)
tokenizer.push_to_hub(HF_REPO, token=HF_TOKEN)

# Write model card
card = f"""---
language: en
license: llama3.1
base_model: meta-llama/Meta-Llama-3.1-8B-Instruct
tags:
  - qlora
  - peft
  - pharmaceutical
  - fda-compliance
  - gmp
  - unsloth
---

# LLaMA-3.1-8B Pharmaceutical Compliance QLoRA

Fine-tuned [LLaMA-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) on 500 FDA pharmaceutical compliance instruction pairs using QLoRA + Unsloth.

## Model Details

| Property | Value |
|---|---|
| Base Model | meta-llama/Meta-Llama-3.1-8B-Instruct |
| Method | QLoRA 4-bit NF4 + LoRA rank 64 |
| Framework | Unsloth (2x faster, 60% less VRAM) |
| Domain | FDA CFR Title 21, GMP, ICH guidelines |
| Training Samples | 450 |
| Epochs | 3 |
| GPU | A100 40GB |

## Domain Coverage

- 21 CFR Part 210/211 (cGMP)
- 21 CFR Part 201 (Drug labeling)
- ICH Q8/Q9/Q10 (Pharmaceutical quality)
- OOS investigations, CAPA writing
- Deviation reports, process validation
- Bioequivalence requirements

## Usage

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="{HF_REPO}",
    max_seq_length=1024,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
```

## Author

<!-- Add your name and link your W&amp;B run when publishing -->
W&B Run: {wandb_run.url}
"""

card_path = Path(OUTPUT_DIR) / "README.md"
card_path.write_text(card)
HfApi().upload_file(
    path_or_fileobj=str(card_path),
    path_in_repo="README.md",
    repo_id=HF_REPO, token=HF_TOKEN,
)

wandb.finish()

print(f"\n✅ Done!")
print(f"   🤗 Model: https://huggingface.co/{HF_REPO}")
print(f"   📊 W&B:   {wandb_run.url}")

"""## Cell 10: Interactive Demo
Run any time to test your fine-tuned model.
"""

def ask_pharma(question: str):
    response = ask(question, max_new_tokens=600)
    print(f"\n💊 Q: {question}")
    print(f"\n📋 Answer:")
    print("-" * 55)
    print(response)
    print("-" * 55)

# Test questions - change these to anything you want
ask_pharma("What are FDA stability testing requirements under ICH Q1A?")
ask_pharma("Explain the difference between a 483 observation and an FDA Warning Letter.")
ask_pharma("What constitutes an adequate OOS investigation under 21 CFR 211.192?")

