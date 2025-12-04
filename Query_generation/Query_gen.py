
import io
import pandas as pd
import os
import json
import random
from typing import List, Dict, Any, Tuple
import json_repair
from groq import Groq

key=os.getenv("GROQ_API_KEY")
#@title Query example data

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
evidence=list(evidence[0])[:3]#.extend(list(evidence2[0]))
evidence.extend(list(evidence2[0]))
example_synthetic_transcript=[
{
  "transcript_id": "sh-001",
  "time_of_interaction": "2025-11-20 09:15:00",
  "domain": "SmartHome",
  "intent": "Device Setup Confusion",
  "reason_for_call": "Customer unable to finish onboarding their smart bulb.",
  "conversation": [
    {"speaker":"Customer","text":"hi i just bought a lumina smart bulb and it won’t finish setup"},
    {"speaker":"Agent","text":"i can help what step are you stuck on"},
    {"speaker":"Customer","text":"the app keeps saying pairing timed out"},
    {"speaker":"Agent","text":"are you on a 2.4ghz network or 5ghz"},
    {"speaker":"Customer","text":"uh i think 5ghz"},
    {"speaker":"Agent","text":"the bulb only supports 2.4ghz could you switch networks"},
    {"speaker":"Customer","text":"okay trying that now"},
    {"speaker":"Agent","text":"let me know if the bulb starts blinking again"},
    {"speaker":"Customer","text":"yes it’s blinking fast now"},
    {"speaker":"Agent","text":"great that means pairing mode is active"},
    {"speaker":"Customer","text":"the app is scanning now"},
    {"speaker":"Agent","text":"you should see it appear as lumina-setup"},
    {"speaker":"Customer","text":"yup i see it"},
    {"speaker":"Agent","text":"tap it and wait for the confirmation tone"},
    {"speaker":"Customer","text":"done still spinning"},
    {"speaker":"Agent","text":"sometimes it takes 30 seconds"},
    {"speaker":"Customer","text":"okay… now it says connected"},
    {"speaker":"Agent","text":"perfect setup is complete"},
    {"speaker":"Customer","text":"thanks i thought it was broken"},
    {"speaker":"Agent","text":"happy to help enjoy your smart bulb"}
  ]
},


{
  "transcript_id": "sh-002",
  "time_of_interaction": "2025-11-20 10:03:00",
  "domain": "SmartHome",
  "intent": "App Connectivity",
  "reason_for_call": "Customer app not detecting their smart thermostat.",
  "conversation":[
    {"speaker":"Customer","text":"hi the app can’t find my thermostat anymore"},
    {"speaker":"Agent","text":"did it recently disconnect from wifi"},
    {"speaker":"Customer","text":"yeah my router rebooted last night"},
    {"speaker":"Agent","text":"thermostats don’t auto reconnect sometimes"},
    {"speaker":"Customer","text":"so what do i do"},
    {"speaker":"Agent","text":"press and hold the side button for 5 seconds"},
    {"speaker":"Customer","text":"okay holding"},
    {"speaker":"Agent","text":"you should see a green pulse"},
    {"speaker":"Customer","text":"yes green light"},
    {"speaker":"Agent","text":"great that’s pairing mode"},
    {"speaker":"Customer","text":"app still shows nothing"},
    {"speaker":"Agent","text":"try refreshing the devices list"},
    {"speaker":"Customer","text":"oh now it popped up"},
    {"speaker":"Agent","text":"select it and confirm"},
    {"speaker":"Customer","text":"done"},
    {"speaker":"Agent","text":"wifi restored"},
    {"speaker":"Customer","text":"cool thanks"},
    {"speaker":"Agent","text":"anything else today"},
    {"speaker":"Customer","text":"no that’s all"},
    {"speaker":"Agent","text":"have a good day"}
  ]
},


{
  "transcript_id": "sh-003",
  "time_of_interaction": "2025-11-20 11:22:00",
  "domain": "SmartHome",
  "intent": "Warranty & Replacement",
  "reason_for_call": "Customer's smart camera stopped powering on.",
  "conversation":[
    {"speaker":"Customer","text":"hi my smart camera won’t turn on at all"},
    {"speaker":"Agent","text":"did you try a different outlet"},
    {"speaker":"Customer","text":"yes three of them"},
    {"speaker":"Agent","text":"do you see any indicator lights"},
    {"speaker":"Customer","text":"no it’s totally dead"},
    {"speaker":"Agent","text":"how long have you had it"},
    {"speaker":"Customer","text":"six months"},
    {"speaker":"Agent","text":"okay that’s within warranty"},
    {"speaker":"Customer","text":"so can i get a replacement"},
    {"speaker":"Agent","text":"we need serial number first"},
    {"speaker":"Customer","text":"it’s cam4429lx"},
    {"speaker":"Agent","text":"thank you verifying"},
    {"speaker":"Customer","text":"okay"},
    {"speaker":"Agent","text":"yes it’s covered"},
    {"speaker":"Customer","text":"great"},
    {"speaker":"Agent","text":"we’ll ship you a new one"},
    {"speaker":"Customer","text":"when will it arrive"},
    {"speaker":"Agent","text":"2–4 days"},
    {"speaker":"Customer","text":"perfect thanks"},
    {"speaker":"Agent","text":"happy to help"}
  ]
},



{
  "transcript_id": "sh-004",
  "time_of_interaction": "2025-11-20 12:10:00",
  "domain": "SmartHome",
  "intent": "Voice Assistant Misactivation",
  "reason_for_call": "Device wakes up when no one is speaking.",
  "conversation":[
    {"speaker":"Customer","text":"my speaker keeps activating randomly"},
    {"speaker":"Agent","text":"does it trigger in a noisy room"},
    {"speaker":"Customer","text":"yeah near the tv"},
    {"speaker":"Agent","text":"voices from shows can sound like commands"},
    {"speaker":"Customer","text":"can we fix that"},
    {"speaker":"Agent","text":"reduce sensitivity in settings"},
    {"speaker":"Customer","text":"okay where"},
    {"speaker":"Agent","text":"app > device > wake word"},
    {"speaker":"Customer","text":"i see sensitivity slider"},
    {"speaker":"Agent","text":"set it to low"},
    {"speaker":"Customer","text":"done"},
    {"speaker":"Agent","text":"any improvement"},
    {"speaker":"Customer","text":"still triggers sometimes"},
    {"speaker":"Agent","text":"you can disable tv mode"},
    {"speaker":"Customer","text":"what’s that"},
    {"speaker":"Agent","text":"blocks recognition during loud audio"},
    {"speaker":"Customer","text":"enabled"},
    {"speaker":"Agent","text":"should help greatly"},
    {"speaker":"Customer","text":"thanks"},
    {"speaker":"Agent","text":"you’re welcome"}
  ]
},



{
  "transcript_id": "sh-005",
  "time_of_interaction": "2025-11-20 13:18:00",
  "domain": "SmartHome",
  "intent": "Account Linking",
  "reason_for_call": "Customer unable to link third-party service.",
  "conversation":[
    {"speaker":"Customer","text":"i can't link my streamplus account to your hub"},
    {"speaker":"Agent","text":"what error do you see"},
    {"speaker":"Customer","text":"authorization failed"},
    {"speaker":"Agent","text":"did you allow popups"},
    {"speaker":"Customer","text":"maybe not"},
    {"speaker":"Agent","text":"enable popups in your browser"},
    {"speaker":"Customer","text":"okay enabled"},
    {"speaker":"Agent","text":"try linking again"},
    {"speaker":"Customer","text":"same error"},
    {"speaker":"Agent","text":"is your streamplus password correct"},
    {"speaker":"Customer","text":"yes"},
    {"speaker":"Agent","text":"try resetting the integration token"},
    {"speaker":"Customer","text":"how"},
    {"speaker":"Agent","text":"streamplus settings > connected apps"},
    {"speaker":"Customer","text":"found it"},
    {"speaker":"Agent","text":"reset token"},
    {"speaker":"Customer","text":"done"},
    {"speaker":"Agent","text":"link again"},
    {"speaker":"Customer","text":"now it works"},
    {"speaker":"Agent","text":"great"}
  ]
},



{
  "transcript_id": "sh-006",
  "time_of_interaction": "2025-11-20 14:10:00",
  "domain": "SmartHome",
  "intent": "Firmware Update Failure",
  "reason_for_call": "Customer’s lock update keeps failing.",
  "conversation":[
    {"speaker":"Customer","text":"my smart lock update keeps failing"},
    {"speaker":"Agent","text":"does it fail at a certain percentage"},
    {"speaker":"Customer","text":"yes 45 percent every time"},
    {"speaker":"Agent","text":"low battery can cause that"},
    {"speaker":"Customer","text":"battery is below 20"},
    {"speaker":"Agent","text":"update requires 50 or more"},
    {"speaker":"Customer","text":"okay charging"},
    {"speaker":"Agent","text":"once it reaches 50 try again"},
    {"speaker":"Customer","text":"it's at 52 now"},
    {"speaker":"Agent","text":"start update"},
    {"speaker":"Customer","text":"progressing…"},
    {"speaker":"Agent","text":"should pass 45 this time"},
    {"speaker":"Customer","text":"yup at 60"},
    {"speaker":"Agent","text":"good sign"},
    {"speaker":"Customer","text":"finished"},
    {"speaker":"Agent","text":"firmware updated"},
    {"speaker":"Customer","text":"thanks"},
    {"speaker":"Agent","text":"anytime"},
    {"speaker":"Customer","text":"bye"},
    {"speaker":"Agent","text":"bye"}
  ]
},



{
  "transcript_id": "sh-007",
  "time_of_interaction": "2025-11-20 15:02:00",
  "domain": "SmartHome",
  "intent": "Battery Drain Complaint",
  "reason_for_call": "Customer’s door sensor battery drains too fast.",
  "conversation":[
    {"speaker":"Customer","text":"my door sensor battery dies every week"},
    {"speaker":"Agent","text":"what mode is it on"},
    {"speaker":"Customer","text":"high sensitivity"},
    {"speaker":"Agent","text":"that uses more power"},
    {"speaker":"Customer","text":"oh"},
    {"speaker":"Agent","text":"set it to medium"},
    {"speaker":"Customer","text":"done"},
    {"speaker":"Agent","text":"how many opens per day"},
    {"speaker":"Customer","text":"maybe 40"},
    {"speaker":"Agent","text":"that's above average"},
    {"speaker":"Customer","text":"so battery drains faster"},
    {"speaker":"Agent","text":"yes"},
    {"speaker":"Customer","text":"any fix"},
    {"speaker":"Agent","text":"use rechargeable cells"},
    {"speaker":"Customer","text":"okay"},
    {"speaker":"Agent","text":"or reduce sensitivity"},
    {"speaker":"Customer","text":"i’ll try that"},
    {"speaker":"Agent","text":"good"},
    {"speaker":"Customer","text":"thanks"},
    {"speaker":"Agent","text":"welcome"}
  ]
},



{
  "transcript_id": "sh-008",
  "time_of_interaction": "2025-11-20 16:00:00",
  "domain": "SmartHome",
  "intent": "Multi-Device Sync Issues",
  "reason_for_call": "Devices not responding together in automation.",
  "conversation":[
    {"speaker":"Customer","text":"my lights and blinds don't sync in my goodnight routine"},
    {"speaker":"Agent","text":"which device triggers first"},
    {"speaker":"Customer","text":"lights turn off instantly"},
    {"speaker":"Agent","text":"blinds delay"},
    {"speaker":"Customer","text":"yeah 10 seconds"},
    {"speaker":"Agent","text":"check automation order"},
    {"speaker":"Customer","text":"lights first"},
    {"speaker":"Agent","text":"set blinds to run simultaneously"},
    {"speaker":"Customer","text":"where is that"},
    {"speaker":"Agent","text":"automation editor"},
    {"speaker":"Customer","text":"found it"},
    {"speaker":"Agent","text":"enable parallel actions"},
    {"speaker":"Customer","text":"okay"},
    {"speaker":"Agent","text":"test routine"},
    {"speaker":"Customer","text":"now both run together"},
    {"speaker":"Agent","text":"great"},
    {"speaker":"Customer","text":"thanks"},
    {"speaker":"Agent","text":"no problem"},
    {"speaker":"Customer","text":"bye"},
    {"speaker":"Agent","text":"bye"}
  ]
},



{
  "transcript_id": "sh-009",
  "time_of_interaction": "2025-11-20 16:50:00",
  "domain": "SmartHome",
  "intent": "Privacy & Data Concerns",
  "reason_for_call": "Customer unsure about microphone usage.",
  "conversation":[
    {"speaker":"Customer","text":"does your hub constantly record my voice"},
    {"speaker":"Agent","text":"no only after wake word"},
    {"speaker":"Customer","text":"are clips stored"},
    {"speaker":"Agent","text":"only if you enable history"},
    {"speaker":"Customer","text":"i didn’t"},
    {"speaker":"Agent","text":"then nothing’s stored"},
    {"speaker":"Customer","text":"good"},
    {"speaker":"Agent","text":"you can also mute mic"},
    {"speaker":"Customer","text":"how"},
    {"speaker":"Agent","text":"press top button"},
    {"speaker":"Customer","text":"light turned red"},
    {"speaker":"Agent","text":"that means muted"},
    {"speaker":"Customer","text":"okay"},
    {"speaker":"Agent","text":"anything else"},
    {"speaker":"Customer","text":"no"},
    {"speaker":"Agent","text":"have a safe day"},
    {"speaker":"Customer","text":"thanks"},
    {"speaker":"Agent","text":"welcome"}
  ]
},



{
  "transcript_id": "sh-010",
  "time_of_interaction": "2025-11-20 17:30:00",
  "domain": "SmartHome",
  "intent": "Automation Routine Errors",
  "reason_for_call": "Customer's morning routine fails randomly.",
  "conversation":[
    {"speaker":"Customer","text":"my morning routine only works half the time"},
    {"speaker":"Agent","text":"which step fails"},
    {"speaker":"Customer","text":"coffee maker doesn’t turn on"},
    {"speaker":"Agent","text":"is it a smart plug"},
    {"speaker":"Customer","text":"yes"},
    {"speaker":"Agent","text":"smart plug may lose network"},
    {"speaker":"Customer","text":"why"},
    {"speaker":"Agent","text":"weak signal"},
    {"speaker":"Customer","text":"router is far"},
    {"speaker":"Agent","text":"try moving plug"},
    {"speaker":"Customer","text":"closer now"},
    {"speaker":"Agent","text":"trigger routine"},
    {"speaker":"Customer","text":"coffee maker turned on"},
    {"speaker":"Agent","text":"works now"},
    {"speaker":"Customer","text":"thanks"},
    {"speaker":"Agent","text":"no worries"},
    {"speaker":"Customer","text":"bye"},
    {"speaker":"Agent","text":"bye"}
  ]
},

{
  "transcript_id": "sch-101",
  "time_of_interaction": "2025-11-22 09:10:00",
  "domain": "Schooling",
  "intent": "Enrollment Requirements",
  "reason_for_call": "Parent is unsure which documents are required for school registration.",
  "conversation": [
    {"speaker":"Parent","text":"hi i’m trying to enroll my daughter and want to check the required documents"},
    {"speaker":"Staff","text":"sure you’ll need her birth certificate"},
    {"speaker":"Parent","text":"okay i have that"},
    {"speaker":"Staff","text":"also proof of address like a utility or lease bill"},
    {"speaker":"Parent","text":"yep i can bring the lease"},
    {"speaker":"Staff","text":"great we also need immunization records"},
    {"speaker":"Parent","text":"i only have a digital copy is that okay"},
    {"speaker":"Staff","text":"yes digital works fine"},
    {"speaker":"Parent","text":"anything else"},
    {"speaker":"Staff","text":"a parent ID and transfer slip if coming from another school"},
    {"speaker":"Parent","text":"she’s new so no transfer slip"},
    {"speaker":"Staff","text":"that’s fine then"},
    {"speaker":"Parent","text":"what time can i come"},
    {"speaker":"Staff","text":"registration hours are 9 to 2"},
    {"speaker":"Parent","text":"i’ll be there tomorrow morning"},
    {"speaker":"Staff","text":"sounds good"},
    {"speaker":"Parent","text":"thanks for the help"},
    {"speaker":"Staff","text":"no problem"},
    {"speaker":"Parent","text":"bye"},
    {"speaker":"Staff","text":"bye"}
  ]
}
               ]



# -----------------------------
# 1. Groq client
# -----------------------------
class Direct():
  def __init__(self) -> None:

    self.client = Groq(
        api_key=key,  # or hardcode if you want (not recommended)
    )

    # -----------------------------
    # 2. Define your query types
    # -----------------------------
    # Fill these in yourself
    self.QUERY_TYPES: Dict[str, Dict] = {
        "A": {
            "name": "evidence",
            "description": "Queries requesting evidence retrieval These queries DO NOT involve asking specific numbers or aggregating questions. these queries are general in nature asking for cases where x occurs or reasons on why x occurs",
            "example_queries": list(evidence[0]),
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
  #extract intent and domain from the json on which we make queries
  def extract_intents_and_domain(self,data):
    final={}
    #each domain should map to all the intents under that domain.
    for transcripts in data:
      domain=transcripts['domain']
      intent=transcripts['intent']
      if domain not in final.keys():
        final[domain]=[]

      else:
        pass
      if intent not in final[domain]:
        final[domain].append(intent)
      else:
        pass
    return final
  def sample_intents_and_domain(self,data):
    final={}
    #should sample upto 6 domains (<max data)
    #then from those sample 6 intents each
    sample_d=min(6,len(data.keys()))
    domains=random.sample(list(data.keys()),sample_d)
    for domain in domains:
      sample_i=min(10,len(data[domain]))
      final[domain]=random.sample(list(data[domain]),sample_i)
    return final
  # -----------------------------
  # 3. Prompt builder
  # -----------------------------
  def build_synthetic_query_prompt(
      self,
      type_key: str,
      num_queries: int,
      transcript_metadata,
  ) -> str:
      """
      type_key: "A", "B", or "C"
      num_queries: how many synthetic queries you want
      """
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


  # -----------------------------
  # 4. Call Groq to generate queries
  # -----------------------------
  def generate_synthetic_queries(
      self,
      type_key: str,
      num_queries: int = 20,
      model: str = "llama-3.3-70b-versatile",
      temperature: float = 0.8,
      transcript_metadata: str = "",
  ) -> List[str]:
      """
      type_key: "A", "B", or "C"
      num_queries: how many queries to ask the model to generate
      """

      if type_key not in self.QUERY_TYPES:
          raise ValueError(f"Unknown type_key '{type_key}'. Use one of: {list(self.QUERY_TYPES.keys())}")

      prompt = self.build_synthetic_query_prompt(type_key, num_queries,transcript_metadata)

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {
                  "role": "system",
                  "content": "You are a careful data generation engine. Always follow the output format exactly.",
              },
              {
                  "role": "user",
                  "content": prompt,
              },
          ],
          temperature=temperature,
          max_tokens=2048,
      )

      content = chat_completion.choices[0].message.content

      # Try to parse the response as JSON
      # If the model screws up slightly, you can add cleanup logic here.
      try:
          data = json.loads(content)
          if not isinstance(data, list):
              raise ValueError("Model output is not a JSON list")
          # ensure all are strings
          data = [str(x) for x in data]
          return data
      except Exception as e:
          print("Failed to parse JSON from model output. Raw content:")
          print(content)
          raise e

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
- Preserve the underlying intent and meaning as much as possible.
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
      """
      Given a persona and a list of queries, rewrite them in that persona's voice.
      Returns:
        [
          {"original": "...", "rewritten": "..."},
          ...
      ]
      """
      prompt = self.build_persona_rewrite_prompt(
          persona_key=persona_key,
          queries=queries,
      )

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {
                  "role": "system",
                  "content": (
                      "You are a careful data generation engine. "
                      "You MUST output valid JSON in the exact requested format, with no extra text."
                  ),
              },
              {
                  "role": "user",
                  "content": prompt,
              },
          ],
          temperature=temperature,
          max_tokens=2048,
      )

      content = chat_completion.choices[0].message.content
      content = content.replace("```", "")

      try:
          data = json.loads(content)
      except Exception as e:
          print("Failed to parse JSON from model output (persona rewrite). Raw content:")
          print(content)
          raise e

      if not isinstance(data, dict):
          raise ValueError("Persona rewrite output is not a JSON object")

      if "rewritten_queries" not in data or not isinstance(data["rewritten_queries"], list):
          raise ValueError("Persona rewrite output must contain 'rewritten_queries' as a list")

      out = []
      for item in data["rewritten_queries"]:
          if not isinstance(item, dict):
              continue
          original = str(item.get("original", "")).strip()
          rewritten = str(item.get("rewritten", "")).strip()
          if not original or not rewritten:
              continue
          out.append({"original": original, "rewritten": rewritten})

      return out

# -----------------------------
# 5. Example usage
# -----------------------------

#@title needle - 2 api calls

class Needle():
# -----------------------------
# 1. Groq client
# -----------------------------
  def __init__(self):
    self.client = Groq(
        api_key=key,
    )

# -----------------------------
# 2. Define your needle types
# -----------------------------
# Fill these in yourself
    self.NEEDLE_TYPES: Dict[str, Dict] = {
        "A": {
            "name": "evidence",
            "description": "Queries which require retrieval of specific instances to back certain claims. these queries DO NOT contain aggregates like 'most' 'least' 'max' etc. it should be reasoning based and causality based. Query should be simple and direct. Query should not be fact retrieval based, i.e they shouldn't be asking for very specific pieces of data",
            "example_queries": list(evidence[0]),
        },
        "B": {
            "name": "numerical",
            "description": "Queries which need to finally yield numerical results, include queries asking about how many, who had the most, what is the least... etc ",
            "example_queries": list(numerical[0]),
        },
        "C": {
            "name": "contridiction",
            "description": "Generate diagnostic questions that center around pattern violations. In contexts where a specific trend, rule, or expected result (X) usually holds, create questions that ask why a contrasting or unexpected event (Y) occurred instead. The questions must probe for causal explanations, exceptions, confounding variables, or special conditions that justify the deviation from the norm",
            "example_queries":list(contridiction[0]),
        },


    }

# -----------------------------
# 3. Prompt builder for needle-injected dataset
# -----------------------------
  def build_needle_dataset_prompt(
      self,
      type_key: str,
      num_transcripts: int = 5,
      num_queries: int = 15,   # kept for signature compatibility, but not used
      domain="School"
  ) -> str:
      cfg = self.NEEDLE_TYPES[type_key]
      needle_name = cfg["name"]
      needle_desc = cfg["description"]
      examples = cfg["example_queries"]
      example_snippet = cfg.get("example_transcripts_snippet", "").strip()

      examples_block = "\n".join(f"- {q}" for q in examples)

      example_block = ""
      if example_snippet:
          example_block = f"""
  Here is an EXAMPLE of the transcript format and style you should follow.
  THIS IS ONLY AN EXAMPLE. You must generate NEW content, not copy it.

  EXAMPLE_TRANSCRIPTS_JSON:
  {example_snippet}
  """

      prompt = f"""
  You are generating a synthetic dataset of transcripts.

  We are working with a particular NEEDLE / QUERY TYPE: "{needle_name}" (code: {type_key}).

  This needle/query type describes WHAT KIND OF QUESTIONS we care about later
  (e.g., numeric counts, refunds, entities, dates, etc.), NOT a different schema.
  All transcripts follow the same general structure: conversations between participants
  like Customer/Agent, Parent/Teacher, etc.

  Description of this needle/query type:
  {needle_desc}

  Here are some example QUESTIONS that belong to this needle/query type
  (just to show you what information should be present in the conversations):
  {examples_block}
  {example_block}

  Your task:

  Create exactly {num_transcripts} transcripts in the following JSON schema:
  The domain of the transcript will be: {domain[0]}:{domain[1]}
  Each transcript object MUST have:
  - "transcript_id": a unique string ID, e.g. "sh-001", "sch-101"
  - "time_of_interaction": ISO-like datetime string, e.g. "2025-11-20 09:15:00"
  - "domain": a short domain label, which in our case will be: {domain[0]}
  - "intent": a short description of the main reason for the interaction
  - "reason_for_call": a one-sentence summary. Keep the reason and the call generic and simple, make sure the reason is something natural for a customer to make a call about.
  - "conversation": an array of message objects

  Each message object in "conversation" MUST have:
  - "speaker": a short label like "Customer", "Agent", "Parent", "Teacher", etc.
  - "text": the utterance text (no newlines inside)

  Each conversation should be realistic dialog (20-25 turns each), with at least one or two
  specific "needle" facts per transcript that match this needle/query type
  (e.g., amounts/dates/IDs if this type is numeric or entity-heavy).

  OUTPUT FORMAT (VERY IMPORTANT):
  Return ONLY a single JSON object with EXACTLY the following structure:

  {{
    "transcripts": [
      {{
        "transcript_id": "...",
        "time_of_interaction": "...",
        "domain": "...",
        "intent": "...",
        "reason_for_call": "...",
        "conversation": [
          {{
            "speaker": "...",
            "text": "..."
          }}
        ]
      }}
    ]
  }}

  CRITICAL RULES:
  - The top-level value MUST be a JSON object with key "transcripts".
  - "transcripts" MUST be a JSON array of transcript objects as described.
  - Do NOT wrap the JSON in markdown.
  - Do NOT include comments like // or /* */ in the actual output.
  - Do NOT include any explanation outside the JSON.
  """
      return prompt.strip()



# -----------------------------
# 4. Call Groq to generate dataset + queries
# -----------------------------
  def generate_needle_dataset(
      self,
      type_key: str,
      num_transcripts: int = 5,
      num_queries: int = 15,   # kept for compatibility, but unused here
      model: str = 'openai/gpt-oss-120b',#"llama-3.1-8b-instant",
      temperature: float = 0.8,
      domain="School",
  ) -> Dict[str, Any]:
      """
      Generates transcripts only (no queries).
      Returns:
        {
          "transcripts": [ { ... }, ... ],
          "queries": []   # included for backward compatibility
        }
      """

      if type_key not in self.NEEDLE_TYPES:
          raise ValueError(f"Unknown type_key '{type_key}'. Use one of: {list(self.NEEDLE_TYPES.keys())}")

      prompt = self.build_needle_dataset_prompt(
          type_key=type_key,
          num_transcripts=num_transcripts,
          num_queries=num_queries,  # not really used in prompt anymore except text
          domain=domain,
      )

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {
                  "role": "system",
                  "content": (
                      "You are a careful data generation engine. "
                      "You MUST output valid JSON in the exact requested format, with no extra text."
                  ),
              },
              {
                  "role": "user",
                  "content": prompt,
              },
          ],
          temperature=temperature,
          max_tokens=4096,
      )

      content = chat_completion.choices[0].message.content

      # remove ``` fences if any
      content = content.replace("```", "")
      try:
          data = json.loads(content)
      except Exception as e:
          print("Failed to parse JSON from model output. Raw content:")
          print(content)
          raise e

      if not isinstance(data, dict):
          raise ValueError("Model output is not a JSON object")

      if "transcripts" not in data:
          raise ValueError("Model output must contain 'transcripts' key")

      if not isinstance(data["transcripts"], list):
          raise ValueError("'transcripts' must be a list")

      # Clean transcripts a bit
      cleaned_transcripts = []
      for t in data["transcripts"]:
          if not isinstance(t, dict):
              continue
          transcript_id = str(t.get("transcript_id", "")).strip()
          time_of_interaction = str(t.get("time_of_interaction", "")).strip()
          domain_val = str(t.get("domain", "")).strip()
          intent = str(t.get("intent", "")).strip()
          reason_for_call = str(t.get("reason_for_call", "")).strip()
          conv_raw = t.get("conversation", [])

          conv_clean = []
          if isinstance(conv_raw, list):
              for turn in conv_raw:
                  if not isinstance(turn, dict):
                      continue
                  speaker = str(turn.get("speaker", "")).strip()
                  text = str(turn.get("text", "")).replace("\n", " ").strip()
                  if not text:
                      continue
                  conv_clean.append({"speaker": speaker, "text": text})

          if not transcript_id or not conv_clean:
              continue

          cleaned_transcripts.append({
              "transcript_id": transcript_id,
              "time_of_interaction": time_of_interaction,
              "domain": domain_val,
              "intent": intent,
              "reason_for_call": reason_for_call,
              "conversation": conv_clean,
          })

      return {
          "transcripts": cleaned_transcripts,
          "queries": [],   # filled by second API call
      }
#BUILD QUERY
  def build_query_generation_prompt(
      self,
      type_key: str,
      transcripts: List[Dict[str, Any]],
      num_queries: int = 15,
  ) -> str:
      cfg = self.NEEDLE_TYPES[type_key]
      needle_name = cfg["name"]
      needle_desc = cfg["description"]
      examples = cfg["example_queries"]

      examples_block = "\n".join(f"- {q}" for q in examples)

      transcripts_json = json.dumps(transcripts, ensure_ascii=False, indent=2)

      prompt = f"""
  You are generating ANALYTICS-STYLE QUESTIONS about a given set of transcripts.

  We are working with a specific NEEDLE / QUERY TYPE: "{needle_name}" (code: {type_key}).

  This needle/query type describes WHAT KIND OF QUESTIONS we will ask about from these transcripts
  (e.g., evidence retrieval, numeric aggregation, contradictions)

  Description of this needle/query type:
  {needle_desc}

  Here are some EXAMPLE QUESTIONS of this type:
  {examples_block}

  Below is the dataset of transcripts you should ask questions about.
  Use ONLY information that can be inferred from these transcripts.

  TRANSCRIPTS_JSON:
  {transcripts_json}

  Your task:
  - Generate {num_queries} NEW QUESTIONS that match this needle/query type.
  - Each question MUST be answerable by reading the transcripts above.
  - Use a mix of:
    - questions about specific transcripts (by content, not ID),
    - questions about entities, amounts, times, policies, etc. as appropriate,
    - aggregated questions across multiple transcripts where sensible.
    - Don't ask questions which involve identifying specific transcripts
  OUTPUT FORMAT (VERY IMPORTANT):
  Return ONLY a single JSON object with EXACTLY the following structure:

  {{
    "queries": [
      "Question 1 ...",
      "Question 2 ...",
      "Question 3 ..."
    ]
  }}


  note:Do NOT make queries on 'call duration' the queries must be fully on raw texts

  CRITICAL RULES:
  - The top-level value MUST be a JSON object with key "queries".
  - "queries" MUST be a JSON array of strings.
  - Do NOT wrap the JSON in markdown.
  - Do NOT include comments like // or /* */ in the actual output.
  - Do NOT include any explanation outside the JSON.
  """
      return prompt.strip()
  def generate_needle_queries(
      self,
      type_key: str,
      transcripts: List[Dict[str, Any]],
      num_queries: int = 15,
      model: str = "llama-3.3-70b-versatile",
      temperature: float = 0.8,
  ) -> List[str]:
      """
      Given a needle type and a set of transcripts, generate questions only.
      Returns:
        [ "question 1", "question 2", ... ]
      """

      if type_key not in self.NEEDLE_TYPES:
          raise ValueError(f"Unknown type_key '{type_key}'. Use one of: {list(self.NEEDLE_TYPES.keys())}")

      prompt = self.build_query_generation_prompt(
          type_key=type_key,
          transcripts=transcripts,
          num_queries=num_queries,
      )

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {
                  "role": "system",
                  "content": (
                      "You are a careful data generation engine. "
                      "You MUST output valid JSON in the exact requested format, with no extra text."
                  ),
              },
              {
                  "role": "user",
                  "content": prompt,
              },
          ],
          temperature=temperature,
          max_tokens=4096,
      )

      content = chat_completion.choices[0].message.content
      content = content.replace("```", "")

      try:
          data = json.loads(content)
      except Exception as e:
          print("Failed to parse JSON from model output (queries). Raw content:")
          print(content)
          raise e

      if not isinstance(data, dict):
          raise ValueError("Query generator output is not a JSON object")

      if "queries" not in data or not isinstance(data["queries"], list):
          raise ValueError("Query generator output must contain 'queries' as a list")

      return [str(q) for q in data["queries"]]

  def build_answer_generation_prompt(
      self,
      transcripts: List[Dict[str, Any]],
      queries: List[str],
  ) -> str:
      """
      Build a prompt that asks the model to answer the given queries
      strictly based on the provided transcripts.
      """
      transcripts_json = json.dumps(transcripts, ensure_ascii=False, indent=2)
      queries_json = json.dumps(queries, ensure_ascii=False, indent=2)

      prompt = f"""
You are a question answering engine.

You are given:
1) A dataset of transcripts (customer support style conversations).
2) A list of queries that were designed to be answerable from those transcripts.

You MUST:
- Read the transcripts carefully.
- For EACH query, produce a concise, factual answer.
- Use ONLY information that can be inferred from the transcripts.
- Always write a detailed answer, with quoted text if required. 2-3 lines should be enough.
- If a query truly has no answer in the transcripts, answer with "UNKNOWN".

TRANSCRIPTS_JSON:
{transcripts_json}

QUERIES_JSON:
{queries_json}

Your OUTPUT FORMAT (VERY IMPORTANT):

Return ONLY a single JSON object with EXACTLY the following structure:

{{
  "qa_pairs": [
    {{
      "query": "exact query string 1 here",
      "answer": "your answer here"
    }},
    {{
      "query": "exact query string 2 here",
      "answer": "your answer here"
    }}
  ]
}}

CRITICAL RULES:
- The top-level value MUST be a JSON object with key "qa_pairs".
- "qa_pairs" MUST be a JSON array of objects, each with keys "query" and "answer".
- The "query" string MUST be exactly one of the input queries.
- Do NOT invent new queries.
- Do NOT wrap the JSON in markdown.
- Do NOT include comments like // or /* */ in the actual output.
- Do NOT include any explanation outside the JSON.
"""
      return prompt.strip()

  def generate_needle_answers(
      self,
      transcripts: List[Dict[str, Any]],
      queries: List[str],
      model: str = "llama-3.3-70b-versatile",
      temperature: float = 0.2,
  ) -> List[Dict[str, str]]:
      """
      Given transcripts and queries, call LLM to answer queries.
      Returns:
        [
          {"query": "...", "answer": "..."},
          ...
        ]
      """

      prompt = self.build_answer_generation_prompt(
          transcripts=transcripts,
          queries=queries,
      )

      chat_completion = self.client.chat.completions.create(
          model=model,
          messages=[
              {
                  "role": "system",
                  "content": (
                      "You are a careful question answering engine. "
                      "You MUST output valid JSON in the exact requested format, with no extra text."
                  ),
              },
              {
                  "role": "user",
                  "content": prompt,
              },
          ],
          temperature=temperature,
          max_tokens=4096,
      )

      content = chat_completion.choices[0].message.content
      content = content.replace("```", "")

      try:
          data = json.loads(content)
      except Exception as e:
          print("Failed to parse JSON from model output (answers). Raw content:")
          print(content)
          raise e

      if not isinstance(data, dict):
          raise ValueError("Answer generator output is not a JSON object")

      if "qa_pairs" not in data or not isinstance(data["qa_pairs"], list):
          raise ValueError("Answer generator output must contain 'qa_pairs' as a list")

      # Normalize to list[{"query": str, "answer": str}]
      out = []
      for item in data["qa_pairs"]:
          if not isinstance(item, dict):
              continue
          q = str(item.get("query", "")).strip()
          a = str(item.get("answer", "")).strip()
          if not q:
              continue
          out.append({"query": q, "answer": a})

      return out
class Follow_up:
    def __init__(self, queries):
        """
        queries: list of base queries.
        """
        self.queries = queries
        self.client = Groq(api_key=key)

    # ---------------------------------------
    # Build follow-up query generation prompt
    # ---------------------------------------
    def build_follow_up_prompt(self):
        queries_json = json.dumps(self.queries, ensure_ascii=False, indent=2)

        prompt = f"""
You are generating FOLLOW-UP QUESTIONS.

You are given a list of original queries.  
Your task is to generate NEW follow-up queries that:

- Directly expand, refine, or deepen the original questions.
- Ask for clarification, missing details, exceptions, or edge cases.
- DO NOT depend on any transcripts or external context.
- MUST be based ONLY on what the original queries are about.

Here are the original queries:

ORIGINAL_QUERIES:
{queries_json}

Now generate exactly one FOLLOW-UP QUESTION PER INPUT QUERY.

OUTPUT FORMAT (IMPORTANT):

{{
  "follow_up_queries": [
    "Follow-up question 1 ...",
    "Follow-up question 2 ...",
    "Follow-up question 3 ..."
  ]
}}

RULES:
- Output ONLY valid JSON.
- Do NOT wrap in markdown.
- Do NOT include explanations.
- Do NOT reference transcripts.
"""
        return prompt.strip()

    # ---------------------------------------
    # Call LLM to generate follow-up questions
    # ---------------------------------------
    def generate_follow_up(self, temperature=0.8,
                           model="llama-3.3-70b-versatile"):
        
        prompt = self.build_follow_up_prompt()

        chat = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful data generation engine. "
                        "You MUST output valid JSON only."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=temperature,
            max_tokens=4096,
        )

        content = chat.choices[0].message.content.replace("```", "")

        try:
            data = json.loads(content)
        except Exception:
            print("Failed to parse follow-up JSON. Raw output:")
            print(content)
            raise

        # Validate
        if ("follow_up_queries" not in data or 
            not isinstance(data["follow_up_queries"], list)):
            raise ValueError("JSON must contain 'follow_up_queries' as a list.")

        return data["follow_up_queries"]

# -----------------------------
# 5. Example usage
# -----------------------------
def needle_main(TYPE="A",NUM_QUERIES=15,DOMAIN='Motorcycle manufacture'):#TODO:
    # TYPE = "A"          # "A", "B", "C", "D", "E"
    NUM_TRANSCRIPTS = 3
    # NUM_QUERIES = 15
    needle=Needle()
    domain = DOMAIN

    # 1) Generate transcripts only
    #
    #TODO: generate dataset iteratively 3 at a time or 5 at a time
    dataset = needle.generate_needle_dataset(
        type_key=TYPE,
        num_transcripts=NUM_TRANSCRIPTS,
        num_queries=NUM_QUERIES,  # kept for signature, but only affects text in prompt
        domain=domain,
    )

    transcripts = dataset["transcripts"]

    # write transcripts
    with open("synthetic_transcripts.json", "w") as f:
        json.dump(transcripts, f, indent=2, ensure_ascii=False)

    # 2) Generate queries based on those transcripts
    queries = needle.generate_needle_queries(
        type_key=TYPE,
        transcripts=transcripts,
        num_queries=NUM_QUERIES,
    )
    # 3) Answer those queries based on the same transcripts
    qa_pairs = needle.generate_needle_answers(
        transcripts=transcripts,
        queries=queries,
    )

    # write combined structures
    combined = {
        "transcripts": transcripts,
        "queries": queries,
        "qa_pairs": qa_pairs,
    }

    with open("synthetic_output.json", "w") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    # some debug prints
    print("Transcripts:")
    for t in transcripts:
        print(f"- {t['transcript_id']} | {t['domain']} | {t['intent']} | {t['time_of_interaction']}")
        print(f"  Reason: {t['reason_for_call']}")
        print(f"  Turns: {len(t['conversation'])}")
        print()

    print("\nQueries:")
    for i, q in enumerate(queries, start=1):
        print(f"{i:02d}. {q}")

    print("\nQA Pairs:")
    for pair in qa_pairs:
        print(f"Q: {pair['query']}")
        print(f"A: {pair['answer']}")
        print()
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

    # Stage 1: Generate neutral queries
    synthetic = direct.generate_synthetic_queries(
        TYPE,
        num_queries=NUM_QUERIES,
        transcript_metadata=transcript_metadata,
    )

    print(f"Generated {len(synthetic)} base queries for type {TYPE}:")
    for i, q in enumerate(synthetic, start=1):
        print(f"{i:02d}. {q}")

    # If persona == "1", use original queries
    if persona == "1":
        final_queries = synthetic

    else:
        # Stage 2: Rewrite in persona voice
        persona_qa = direct.rewrite_queries_with_persona(
            persona_key=persona,
            queries=synthetic,
        )

        print(f"\nPersona '{persona}' rewrites:")
        for i, pair in enumerate(persona_qa, start=1):
            print(f"{i:02d}. ORIGINAL : {pair['original']}")
            print(f"    REWRITTEN: {pair['rewritten']}")

        # Keep only rewritten text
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

#@title Individual implimentations
def impliment_direct():
  ORIGINAL_JSON = './content/Transcripts.json'
  with open(ORIGINAL_JSON, 'r', encoding='utf-8') as f:
    all_data=json.loads(f.read())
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
    print("INVALID Query type. choosing defult")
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
main()