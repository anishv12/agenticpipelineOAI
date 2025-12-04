#@title implimentation with Iterative Learning ( IL )

import io
import pandas as pd
import os
import json
import random
from typing import List, Dict, Any, Tuple
import json_repair
from groq import Groq
from difflib import SequenceMatcher

# Set your key here
key=os.getenv("GEMINI_API_KEY")

# ==========================================
# 1. IL COMPONENTS (VALIDATOR & OPTIMIZER)
# ==========================================

class AdvancedQueryValidator:
    def __init__(self, client):
        self.client = client
        self.generated_history = [] # For Uniqueness check

    def score(self, query: str, query_type_def: Dict, intended_intent: str, domain: str) -> Tuple[float, str]:
        """
        Scores a query from 0.0 to 1.0 based on:
        1. Fidelity (Does it match the Intent/Domain?) - VIA LLM API
        2. Complexity (Does it use logic/math?) - STATIC CHECK
        3. Verifiability (Does it match the Query Type requirements?) - STATIC CHECK
        4. Uniqueness (Is it a duplicate?) - STATIC CHECK
        """
        query_lower = query.lower()
        feedback = []

        # --- A. API-BASED FIDELITY CHECK (The "Judge") ---
        # We ask a fast model to rate relevance to the specific business intent.
        fidelity_prompt = f"""
        You are a strict Data Quality Auditor.
        Task: Rate relevance of a user query to a specific Business Intent.
        Context: Domain: "{domain}" | Intent: "{intended_intent}"
        User Query: "{query}"

        Scoring:
        - 1.0: Perfect match. Clearly asks about {intended_intent}.
        - 0.5: Weak match. Related but vague.
        - 0.0: Irrelevant. Wrong topic.

        Return ONLY JSON: {{ "score": <float>, "reason": "<short explanation>" }}
        """
        try:
            chat_completion = self.client.chat.completions.create(
                model="llama-3.1-8b-instant", # Fast model
                messages=[{"role": "user", "content": fidelity_prompt}],
                temperature=0.0, max_tokens=100
            )
            data = json.loads(chat_completion.choices[0].message.content.replace("```json", "").replace("```", ""))
            fidelity_score = float(data.get("score", 0.5))
            if fidelity_score < 0.7: feedback.append(f"Judge: {data.get('reason', 'Off-topic')}")
        except:
            fidelity_score = 0.5 # Fallback

        # --- B. COMPLEXITY CHECK (Static) ---
        # Logic/Math markers
        complexity_markers = ["because", "due to", "as a result", "as a result of", "leads to", "results in", "causes", "triggered by", "stems from", "originates from", "therefore", "consequently", "if", "if then", "only when", "unless", "depends on", "contingent on", "provided that", "in the event that", "when X causes Y", "cascading effect", "knock-on effect", "unclear whether", "mixed reasons", "overlapping causes", "combination of factors", "partially due to", "influenced by", "linked to", "associated with", "intertwined with", "customer believes", "agent claims", "misattributed cause", "mistaken assumption", "misunderstanding triggered by", "normally X would cause Y but", "unexpectedly", "despite", "even though", "exception to", "after", "before", "once", "following", "escalated because", "triggered escalation", "frustration built after", "process led to", "policy caused", "system error caused"]

        marker_count = sum(1 for m in complexity_markers if m in query_lower)

        # Exception: "Ambiguous" queries don't need complexity
        type_name = query_type_def.get("name", "").lower()
        if "ambiguous" in type_name or "border_line" in type_name:
            complexity_score = 1.0
        else:
            # Normal queries need at least 1 marker for 0.6, 2+ for 1.0
            complexity_score = 1.0 if marker_count >= 2 else (0.6 if marker_count == 1 else 0.2)
            if complexity_score < 0.6: feedback.append("Too simple. Needs aggregation or logic (e.g., 'average', 'if').")

        # --- C. VERIFIABILITY CHECK (Static) ---
        hard_facts = ["how many", "timestamp", "id", "amount", "duration", "exact"]
        soft_ops = ["feel", "opinion", "think", "satisfied", "maybe"]

        has_hard = any(t in query_lower for t in hard_facts)
        has_soft = any(t in query_lower for t in soft_ops)

        verifiability_score = 0.5
        if "numerical" in type_name or "evidence" in type_name:
            verifiability_score = 1.0 if has_hard else 0.0
            if not has_hard: feedback.append("Needs specific hard facts/numbers.")
        elif "ambiguous" in type_name:
            verifiability_score = 1.0 if has_soft else 0.0
            if not has_soft: feedback.append("Needs to be subjective/opinion-based.")

        # --- D. UNIQUENESS CHECK (Static) ---
        uniqueness_score = 1.0
        for old_q in self.generated_history[-50:]:
            if SequenceMatcher(None, query_lower, old_q.lower()).ratio() > 0.85:
                uniqueness_score = 0.0
                feedback.append("Duplicate query.")
                break

        # --- FINAL SCORE CALCULATION ---
        # Weights: Fidelity (40%), Verifiability (30%), Complexity (20%), Uniqueness (10%)
        final_score = (0.4 * fidelity_score) + (0.3 * verifiability_score) + (0.2 * complexity_score) + (0.1 * uniqueness_score)

        feedback_str = " ".join(feedback) if feedback else "Good quality."

        # Only add to history if it passes a baseline
        if final_score > 0.6:
            self.generated_history.append(query)

        return final_score, feedback_str


class ILOptimizer:
    def __init__(self, client):
        self.client = client
        self.validator = AdvancedQueryValidator(client)

    def optimize(self, query: str, query_type_def: Dict, intent: str, domain: str, model: str) -> str:
        current_query = query
        # We only loop twice to save time/cost. If it's still bad, we return the best effort.
        max_attempts = 2

        for attempt in range(max_attempts + 1):
            # 1. Score
            score, feedback = self.validator.score(current_query, query_type_def, intent, domain)

            # 2. Check Threshold (e.g. 0.75 is "Good Enough")
            if score >= 0.75:
                return current_query

            # 3. If failing, Rewrite (The "Policy Update")
            print(f"    [IL-Optimization] Score: {score:.2f} | Feedback: {feedback} | Rewriting...")

            rewrite_prompt = f"""
            You are an Expert Query Engineer.

            Original Query: "{current_query}"
            Critique: {feedback}
            Target Context: Domain="{domain}", Intent="{intent}"
            Query Type: {query_type_def['description']}

            Task: Rewrite the query to fix the critique. Keep it natural but specific.
            Output: ONLY the rewritten string. No quotes.
            """
            try:
                chat = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": rewrite_prompt}],
                    temperature=0.7, max_tokens=150
                )
                current_query = chat.choices[0].message.content.strip().replace('"', '')
            except:
                break # If API fails, return current

        return current_query

# ==========================================
# 2. DATA LOADING (Example Data)
# ==========================================

evidence2=pd.read_csv(io.StringIO('''
"""Which medications or travel history require a deferral period before donating blood, and how long are these periods?"""
"""What pre-existing conditions or medications would temporarily prevent someone from donating blood?"""
'''), header=None)

evidence=pd.read_csv(io.StringIO('''
When does policy clarification fail and cause escalation?
"When does a pricing surprise lead to frustration, followed by an attempt to retain the agent? "
Why and when do agents transfer the call
What makes the customer demand compensation
Which instance shows a refund denial and then a threat to leave?
"Identify an instance where unclear steps cause repeated customer confusion, making the agent restate the process multiple times."
"Find an instance where the agent says the issue is resolved, but the customer disagrees."
"What leads the agent to promise a callback, but the customer refuses to wait"
'''), header=None)

ambiguous=pd.read_csv(io.StringIO('''
"""What would have happened if the agent had offered a 50% discount instead of 10%?"""
"""Do you think the complaints regarding refund requests will increase in the upcoming week?"""
"""Suppose the call was handled by a senior agent; would the outcome have been better?"""
"""Do you think the agent handled the situation of customers requesting extra credit limit effectively?"""
"""Will this customer churn after this conversation?"""
"""How much would you rate the agents overall perfomance on flight related queries?"""
"""What other outcome would have been better here?"""
"""What's the underlying phsycological drive for the customer's frustration?"""
"""How do typical agent–customer interactions change when one side is frustrated for reasons outside the conversation?"""
"""What kind of tone do you think most costumers would expect before the conversation even starts?"""
"""If the industry standard changed overnight, how do you think agent–customer dynamics would shift?"""
"""What would you say is the biggest unspoken factor influencing most customer–agent exchanges?"""
"""What do you believe is the most overlooked aspect of agent–customer communication?"""
"""Can we expect more flight delays next month?"""
Identify all resolution status categories where the average call duration (conversation length) is shorter than the overall average call duration for the entire dataset.
"For the 'Insurance' domain, what is the call intent that requires the longest average call duration?"
'''), header=None)

border_line=pd.read_csv(io.StringIO('''
"""What is the customer's stated account number?"","
"""What specific product model did the customer inquire about?"","
'''), header=None)


multi_span=pd.read_csv(io.StringIO('''
"Which domain is the most efficient? That is, which domain has the lowest average call duration (conversation length) for calls that achieve a 'fully resolved' status"
"Among all calls that resulted in a 'sale completed' primary outcome, which specific call intent has the shortest average call duration (conversation length)?"
"For the 'Insurance' domain, compare the average call duration for calls that resulted in a 'retention successful' primary outcome versus those that resulted in a 'sale completed' primary outcome?"
"For each domain, what is the ratio of 'fully resolved' calls to 'pending customer action' calls? Which domain exhibits the highest ratio (i.e., the best success-to-pending rate)?"
"Among the top three call intents by volume, what percentage of calls resulted in a 'sale completed' primary outcome for each?"
"For the 'Flight' domain, identify the single intent that contributes the highest volume of calls ending in an 'escalated' resolution status."
'''), header=None)

contridiction=pd.read_csv(io.StringIO('''
"In the weight-management transcript, how can the vet say 30 lbs is “okay” while the breed chart says the maximum is 28 lbs? What numerical explanation resolves the conflict?"
"Why does the breeder suggest a 3-week interval while the clinic uses 4 weeks, and what numerical reasoning makes both technically valid?"
'''), header=None)
numerical=pd.read_csv(io.StringIO('''
"How many pet transcripts involve weight-related numbers (either gain or loss), and what are the exact numerical changes mentioned?"
"Which transcript contains the greatest difference between two fare amounts, and what is that difference?"
What is the numerical difference between the ETA shown in the app and the actual arrival time in the ETA dispute transcript?
'''), header=None)
evidence=list(evidence[0])[:3]
evidence.extend(list(evidence2[0]))

# ==========================================
# 3. DIRECT GENERATION CLASS (UPDATED WITH IL)
# ==========================================
class Direct():
  def __init__(self) -> None:
    self.client = Groq(api_key=key)

    # Initialize the Optimizer
    self.optimizer = ILOptimizer(self.client)

    # Define your query types
    self.QUERY_TYPES: Dict[str, Dict] = {
        "A": {
            "name": "evidence",
            "description": "Queries requesting evidence retrieval These queries DO NOT involve asking specific numbers or aggregating questions. these queries are general in nature asking for cases where x occurs or reasons on why x occurs",
            "example_queries": list(evidence),
        },
        "B": {
            "name": "Ambigous",
            "description": "queries which are vague and have no real answer.",
            "example_queries": list(ambiguous[0]),
        },
        "C": {
            "name": "border_line",
            "description": "Queries to confuse the router LLM. The router decides if a query is Evidence retrieval based (show me cases where refunds are given), Fact retrieval based(What specific product model did the customer inquire about?), or numerical(How many people got a refund?), the goal of these queries are to sound like they belong to a category the do not.",
            "example_queries":list(["Retrieve the exact phrasing the agent used to explain the company's return policy for digital goods."]),
        },
        "D": {
            "name": "Multi-span aggregation",
            "description": "Queries which require the LLM to use multiple tools.",
            "example_queries":list(multi_span[0]),
        },
        "E": {
            "name": "numerical",
            "description": "Queries which need to finally yield numerical results, include queries asking about how many, who had the most, what is the least... etc ",
            "example_queries": list(numerical[0]),
        },
        "F": {
            "name": "contridiction",
            "description": "Generate diagnostic questions that center around pattern violations. In contexts where a specific trend, rule, or expected result (X) usually holds, create questions that ask why a contrasting or unexpected event (Y) occurred instead. The questions must probe for causal explanations, exceptions, confounding variables, or special conditions that justify the deviation from the norm",
            "example_queries":list(contridiction[0]),
        },

    }
    self.PERSONALITIES: Dict[str, Dict] = {
        "1": {
            "name": "NONE",
            "Personality": "NONE, NO CHANGE TO ORIGINAL QUERY",

            "example_queries": list(["Which customer explicitly stated a date of purchase?","List the exact reason the agent denied the refund."]),
        },
        "2": {
            "name": "Manager",
            "Personality": "Frustrated,impatient, terse",
            "example_queries": ['I need this fast. Just give me the numbers. Why are these calls failing?'],
        },
        "3": {
            "name": "Simple man",
            "Personality": "vague and general and simple",
            "example_queries":list(["why do some people get refunds?",'What discounts are effective?']),
        },

    }

  def extract_intents_and_domain(self,data):
    final={}
    for transcripts in data:
      domain=transcripts['domain']
      intent=transcripts['intent']
      if domain not in final.keys():
        final[domain]=[]
      if intent not in final[domain]:
        final[domain].append(intent)
    return final

  def sample_intents_and_domain(self,data):
    final={}
    sample_d=min(6,len(data.keys()))
    domains=random.sample(list(data.keys()),sample_d)
    for domain in domains:
      sample_i=min(10,len(data[domain]))
      final[domain]=random.sample(list(data[domain]),sample_i)
    return final

  def build_synthetic_query_prompt(
      self,
      type_key: str,
      num_queries: int,
      transcript_metadata,
  ) -> str:
      cfg = self.QUERY_TYPES[type_key]
      type_name = cfg["name"]
      type_desc = cfg["description"]
      examples = cfg["example_queries"]

      examples_block = "\n".join(f"- {q}" for q in examples)

      prompt = f"""
  You are generating synthetic user queries for data augmentation.
  We are working with query type: "{type_name}" (code: {type_key}).

  Description of this query type:
  {type_desc}

  Here are some example queries of this type:
  {examples_block}

  Your task:
  - Generate {num_queries} NEW queries that match this type.
  - Do NOT repeat the examples above.
  - Make them realistic and diverse.
  - Keep each query short and natural, like a real user question.
  VERY IMPORTANT OUTPUT FORMAT:
  Return ONLY a JSON array of strings, like:
  [
    "query 1 ...",
    "query 2 ...",
    ...
  ]
  note: the queries are which are being made are for transcripts which are of the following domain, and make sense under the following intents under each domain
  {transcript_metadata}
  The query should be some information the company owner would want to know, like what leads to refunds, how many people find the policy confusing etc
  Do NOT make queries on 'call duration' the queries must be fully on raw texts
  Do NOT add any explanation or text outside the JSON.
  """
      return prompt.strip()

  def generate_synthetic_queries(
      self,
      type_key: str,
      num_queries: int = 20,
      model: str = "llama-3.3-70b-versatile",
      temperature: float = 0.8,
      transcript_metadata: Any = "",
  ) -> List[str]:

      if type_key not in self.QUERY_TYPES:
          raise ValueError(f"Unknown type_key '{type_key}'. Use one of: {list(self.QUERY_TYPES.keys())}")

      # 1. Generate Base Queries (Batch)
      prompt = self.build_synthetic_query_prompt(type_key, num_queries,transcript_metadata)

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {"role": "system", "content": "You are a careful data generation engine. Always follow the output format exactly."},
              {"role": "user", "content": prompt},
          ],
          temperature=temperature,
          max_tokens=2048,
      )

      content = chat_completion.choices[0].message.content
      try:
          data = json.loads(content)
          if not isinstance(data, list):
              raise ValueError("Model output is not a JSON list")
          data = [str(x) for x in data]
      except Exception as e:
          print("Failed to parse JSON from model output. Raw content:")
          print(content)
          return []

      # 2. IL OPTIMIZATION LOOP (Integrated)
      print(f"--- Starting IL Optimization (Threshold: 0.75) ---")
      optimized_queries = []
      query_type_def = self.QUERY_TYPES[type_key]

      # Flatten transcript_metadata (which is a dict of domains->intents) to pick context for validation
      flattened_contexts = []
      if isinstance(transcript_metadata, dict):
          for dom, ints in transcript_metadata.items():
              for i in ints:
                  flattened_contexts.append((dom, i))

      for i, q in enumerate(data):
          # Pick a likely intent context (randomly from available metadata) for validation context
          dom, intent = random.choice(flattened_contexts) if flattened_contexts else ("General", "General")

          print(f"Processing [{i+1}/{len(data)}]: {q[:40]}...")

          # Pass through Optimizer
          final_q = self.optimizer.optimize(q, query_type_def, intent, dom, model)
          optimized_queries.append(final_q)

      return optimized_queries

  def build_persona_rewrite_prompt(
      self,
      persona_key: str,
      queries: List[str],
  ) -> str:
      if persona_key not in self.PERSONALITIES:
          raise ValueError(f"Unknown persona_key '{persona_key}'. Use one of: {list(self.PERSONALITIES.keys())}")

      persona_cfg = self.PERSONALITIES[persona_key]
      persona_name = persona_cfg["name"]
      persona_desc = persona_cfg["Personality"]
      persona_examples = persona_cfg["example_queries"]

      queries_json = json.dumps(queries, ensure_ascii=False, indent=2)
      persona_examples_block = "\n".join(f"- {q}" for q in persona_examples)

      prompt = f"""
You are rewriting queries to sound like they come from a specific persona.

Persona:
- Name: {persona_name}
- Personality: {persona_desc}

Here are example queries in this persona's style:
{persona_examples_block}

You are given a list of original, neutral queries (as JSON):

ORIGINAL_QUERIES_JSON:
{queries_json}

Your task:
- For EACH original query, rewrite it so it sounds like it is asked by this persona.
- Preserve the undeILying intent and meaning as much as possible.
- You may change tone, phrasing, and word choice to match the persona.
- Do NOT add new information or change what the question is about.
- If a query is already basically in this persona's style, you may still lightly adjust it.

OUTPUT FORMAT (VERY IMPORTANT):
Return ONLY a single JSON object with EXACTLY the following structure:

{{
  "rewritten_queries": [
    {{
      "original": "original query 1 here",
      "rewritten": "rewritten query 1 here in persona style"
    }},
    {{
      "original": "original query 2 here",
      "rewritten": "rewritten query 2 here in persona style"
    }}
  ]
}}

CRITICAL RULES:
- The top-level value MUST be a JSON object with key "rewritten_queries".
- "rewritten_queries" MUST be a JSON array of objects, each with keys "original" and "rewritten".
- The "original" string MUST be exactly one of the input queries.
- Do NOT wrap the JSON in markdown.
- Do NOT include comments like // or /* */ in the actual output.
- Do NOT include any explanation outside the JSON.
"""
      return prompt.strip()

  def rewrite_queries_with_persona(
      self,
      persona_key: str,
      queries: List[str],
      model: str = "llama-3.3-70b-versatile",
      temperature: float = 0.7,
  ) -> List[Dict[str, str]]:
      prompt = self.build_persona_rewrite_prompt(
          persona_key=persona_key,
          queries=queries,
      )

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {"role": "system", "content": "You are a careful data generation engine. You MUST output valid JSON in the exact requested format."},
              {"role": "user", "content": prompt},
          ],
          temperature=temperature,
          max_tokens=2048,
      )

      content = chat_completion.choices[0].message.content.replace("```", "")

      try:
          data = json.loads(content)
      except Exception as e:
          print("Failed to parse JSON from model output (persona rewrite). Raw content:")
          print(content)
          raise e

      if not isinstance(data, dict) or "rewritten_queries" not in data:
          raise ValueError("Persona rewrite output must contain 'rewritten_queries' as a list")

      out = []
      for item in data["rewritten_queries"]:
          if not isinstance(item, dict): continue
          original = str(item.get("original", "")).strip()
          rewritten = str(item.get("rewritten", "")).strip()
          if not original or not rewritten: continue
          out.append({"original": original, "rewritten": rewritten})

      return out

# ==========================================
# 4. NEEDLE & FOLLOW UP CLASSES (UNCHANGED)
# ==========================================
class Needle():
  def __init__(self):
    self.client = Groq(api_key=key)

    self.NEEDLE_TYPES: Dict[str, Dict] = {
        "A": {
            "name": "evidence",
            "description": "Queries requesting evidence retrieval. Query should be simple and direct.",
            "example_queries": list(evidence),
        },
        "B": {
            "name": "numerical",
            "description": "Queries which need to finally yield numerical results.",
            "example_queries": list(numerical[0]),
        },
        "C": {
            "name": "contridiction",
            "description": "Generate diagnostic questions that center around pattern violations.",
            "example_queries":list(contridiction[0]),
        },
    }

  def build_needle_dataset_prompt(self, type_key: str, num_transcripts: int, num_queries: int, domain="School") -> str:
      cfg = self.NEEDLE_TYPES[type_key]
      needle_name = cfg["name"]
      needle_desc = cfg["description"]
      examples = cfg["example_queries"]
      examples_block = "\n".join(f"- {q}" for q in examples)

      prompt = f"""
  You are generating a synthetic dataset of transcripts.
  We are working with NEEDLE / QUERY TYPE: "{needle_name}" (code: {type_key}).
  Description: {needle_desc}
  Example Questions:
  {examples_block}

  Task: Create exactly {num_transcripts} transcripts.
  Domain: {domain[0]}:{domain[1]}
  Schema: JSON object with key "transcripts" containing list of transcript objects.
  Each transcript has: transcript_id, time_of_interaction, domain, intent, reason_for_call, conversation (list of {{speaker, text}}).
  Conversation must be realistic (20-25 turns) and contain facts matching the needle type.
  Output ONLY valid JSON.
  """
      return prompt.strip()

  def generate_needle_dataset(self, type_key: str, num_transcripts: int = 5, num_queries: int = 15, model: str = 'openai/gpt-oss-120b', temperature: float = 0.8, domain="School") -> Dict[str, Any]:
      if type_key not in self.NEEDLE_TYPES:
          raise ValueError(f"Unknown type_key '{type_key}'")

      prompt = self.build_needle_dataset_prompt(type_key, num_transcripts, num_queries, domain)

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {"role": "system", "content": "You are a careful data generation engine. Output valid JSON only."},
              {"role": "user", "content": prompt},
          ],
          temperature=temperature,
          max_tokens=4096,
      )

      content = chat_completion.choices[0].message.content.replace("```", "")
      try:
          data = json.loads(content)
      except Exception as e:
          print("Failed to parse JSON")
          raise e

      # Clean data logic (simplified for brevity, assumes model follows instruction)
      return {"transcripts": data.get("transcripts", []), "queries": []}

  def build_query_generation_prompt(self, type_key: str, transcripts: List[Dict[str, Any]], num_queries: int = 15) -> str:
      cfg = self.NEEDLE_TYPES[type_key]
      needle_name = cfg["name"]
      needle_desc = cfg["description"]
      examples = cfg["example_queries"]
      examples_block = "\n".join(f"- {q}" for q in examples)
      transcripts_json = json.dumps(transcripts, ensure_ascii=False, indent=2)

      prompt = f"""
  Generate {num_queries} ANALYTICS-STYLE QUESTIONS about these transcripts.
  Type: "{needle_name}"
  Description: {needle_desc}
  Examples:
  {examples_block}
  Transcripts:
  {transcripts_json}

  Output ONLY JSON: {{ "queries": ["Q1", "Q2"] }}
  """
      return prompt.strip()

  def generate_needle_queries(self, type_key: str, transcripts: List[Dict[str, Any]], num_queries: int = 15, model: str = "llama-3.3-70b-versatile", temperature: float = 0.8) -> List[str]:
      prompt = self.build_query_generation_prompt(type_key, transcripts, num_queries)
      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[{"role": "system", "content": "Output valid JSON only."}, {"role": "user", "content": prompt}],
          temperature=temperature, max_tokens=4096,
      )
      content = chat_completion.choices[0].message.content.replace("```", "")
      data = json.loads(content)
      return [str(q) for q in data.get("queries", [])]

  def generate_needle_answers(self, transcripts: List[Dict[str, Any]], queries: List[str], model: str = "llama-3.3-70b-versatile", temperature: float = 0.2) -> List[Dict[str, str]]:
      transcripts_json = json.dumps(transcripts, ensure_ascii=False, indent=2)
      queries_json = json.dumps(queries, ensure_ascii=False, indent=2)
      prompt = f"""
      Answer these queries based on the transcripts.
      Transcripts: {transcripts_json}
      Queries: {queries_json}
      Output ONLY JSON: {{ "qa_pairs": [ {{"query": "...", "answer": "..."}} ] }}
      """
      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[{"role": "system", "content": "Output valid JSON only."}, {"role": "user", "content": prompt}],
          temperature=temperature, max_tokens=4096,
      )
      content = chat_completion.choices[0].message.content.replace("```", "")
      data = json.loads(content)
      return data.get("qa_pairs", [])

class Follow_up:
    def __init__(self, queries):
        self.queries = queries
        self.client = Groq(api_key=key)

    def generate_follow_up(self, temperature=0.8, model="llama-3.3-70b-versatile"):
        queries_json = json.dumps(self.queries, ensure_ascii=False, indent=2)
        prompt = f"""
        Generate ONE follow-up question for each input query.
        Input: {queries_json}
        Output ONLY JSON: {{ "follow_up_queries": ["Follow up 1", "Follow up 2"] }}
        """
        chat = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": "Output valid JSON only."}, {"role": "user", "content": prompt}],
            temperature=temperature, max_tokens=4096,
        )
        content = chat.choices[0].message.content.replace("```", "")
        content = content.replace("json", '')
        data = json.loads(content)
        return data.get("follow_up_queries", [])

# ==========================================
# 5. EXECUTION FUNCTIONS
# ==========================================

def needle_main(TYPE="A",NUM_QUERIES=15,DOMAIN='Motorcycle manufacture'):
    NUM_TRANSCRIPTS = 3
    needle=Needle()
    domain = DOMAIN

    dataset = needle.generate_needle_dataset(type_key=TYPE, num_transcripts=NUM_TRANSCRIPTS, num_queries=NUM_QUERIES, domain=domain)
    transcripts = dataset["transcripts"]

    with open("synthetic_transcripts.json", "w") as f:
        json.dump(transcripts, f, indent=2, ensure_ascii=False)

    queries = needle.generate_needle_queries(type_key=TYPE, transcripts=transcripts, num_queries=NUM_QUERIES)
    qa_pairs = needle.generate_needle_answers(transcripts=transcripts, queries=queries)

    combined = {"transcripts": transcripts, "queries": queries, "qa_pairs": qa_pairs}
    with open("synthetic_output.json", "w") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    print("\nQueries:")
    for i, q in enumerate(queries, start=1):
        print(f"{i:02d}. {q}")

    follow_up=input('Do you want follow up queries? (y/n)')
    if follow_up=='y':
      follow=Follow_up(queries)
      sol=follow.generate_follow_up()
      out={'follow_up_queries':sol}
      with open('follow_ups.json',"w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

def direct_main(transcripts, TYPE='A', NUM_QUERIES=10, persona="1"):
    direct = Direct()

    # Extract metadata
    solution = direct.extract_intents_and_domain(transcripts)
    solution= direct.sample_intents_and_domain(solution)
    transcript_metadata = solution

    # Stage 1: Generate neutral queries (INCLUDES IL OPTIMIZATION NOW)
    synthetic = direct.generate_synthetic_queries(
        TYPE,
        num_queries=NUM_QUERIES,
        transcript_metadata=transcript_metadata,
    )

    print(f"Generated {len(synthetic)} optimized queries for type {TYPE}:")
    for i, q in enumerate(synthetic, start=1):
        print(f"{i:02d}. {q}")

    # If persona == "1", use original queries
    if persona == "1":
        final_queries = synthetic
    else:
        # Stage 2: Rewrite in persona voice
        persona_qa = direct.rewrite_queries_with_persona(persona_key=persona, queries=synthetic)
        print(f"\nPersona '{persona}' rewrites:")
        for i, pair in enumerate(persona_qa, start=1):
            print(f"{i:02d}. ORIGINAL : {pair['original']}")
            print(f"    REWRITTEN: {pair['rewritten']}")
        final_queries = [pair["rewritten"] for pair in persona_qa]

    # --- WRITE FINAL QUERIES TO FILE ---
    out = {"queries": final_queries}
    with open("queries.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\nSaved queries.json with", len(final_queries), "queries.")
    follow_up=input('Do you want follow up queries? (y/n)')
    if follow_up=='y':
      follow=Follow_up(final_queries)
      sol=follow.generate_follow_up()
      out={'follow_up_queries':sol}
      with open('Follow_ups.json',"w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

def impliment_direct():
  # Ensure you have your Transcripts.json loaded
  ORIGINAL_JSON = './content/Transcripts.json'
  try:
    with open(ORIGINAL_JSON, 'r', encoding='utf-8') as f:
      all_data=json.loads(f.read())
  except:
      print("Transcripts.json not found. Using empty data.")
      all_data = []

  query_t=input("""Choose from the following which query type you wish to generate
  A:Evidence
  B:Ambigous
  C:Borderline
  D:Multi-Aggregation
  E:Numerical
  F:Contridiction
  """)
  if query_t not in ['A','B','C','D','E','F']:
    print("INVALID Query type. choosing defult")
    query_t='A'
  num=int(input('Enter number of queries you want (max 10): '))
  if num>10 or num<0:
    num=10
  personality=input("""Choose from the following which persona you wish to use to rewrite the
  1
  type: NO PERSONALITY
  Personality: direct generated queries
  2
  type: Manager
  Personality: Frustrated,impatient, terse
  3
  type: Simple man
  Personality": vague and general and simple
  """)
  if personality not in ['1','2','3']:
    print('INVALID PERSONALITY. choosing defult')
    personality='1'

  direct_main(all_data,query_t,num,personality)

def impliment_needle():
  query_t=input("""Choose from the following which query type you wish to generate
  A:Evidence
  B:numerical
  C:contridiction
  """)
  if query_t not in ['A','B','C']:
    print("INVALID Query type. choosing defult A")
    query_t='A'
  num=int(input('Enter number of queries you want (0-5): '))
  if num>5 or num<0:
    num=5
  domain=input('Enter domain of the injection transcripts(example: Pizzeria):\n ')
  domain_description=input("""Add extra details about your chosen domain injection (for example in a pizzeria:Pizzaria and customer interaction) \n """)
  domain=[domain,domain_description]
  needle_main(query_t,num,domain)

def main():
  print("Choose between Direct Query generation (1) And Injection Type (2)")
  choice=input("Direct:1\nInjection:2 \n")
  if choice=='1':
    impliment_direct()
  elif choice == '2':
    impliment_needle()
  else:
    print('Please choose a valid option')
    print('exiting')

if __name__ == "__main__":
    main()#IL