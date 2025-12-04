import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import os
import google.generativeai as genai
import re

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    # Fallback/Error handling
    print("[WARNING] GEMINI_API_KEY not found in environment variables.")
    # api_key = "YOUR_KEY_HERE" # Uncomment for local testing only

if api_key:
    genai.configure(api_key=api_key)

DEFINED_STATES = ["Neutral_Inquiry", "Customer_Frustrated", "Customer_Threatening_Churn", "Booking_Error_Context", "Resolved_Happy"]
DEFINED_ACTIONS = ["Standard_Greeting", "Empathy_Apology", "Explain_Policy_Rigid", "Offer_Promo_Discount", "Tech_Resolution"]

ACTION_FEATURE_MAP = {
    "Standard_Greeting":    [0, 0, 0, 0],
    "Empathy_Apology":      [1, 0, 0, 0],
    "Explain_Policy_Rigid": [0, 1, 0, 0],
    "Offer_Promo_Discount": [0, 0, 1, 0],
    "Tech_Resolution":      [0, 0, 0, 1]
}

def clean_json_string(s):
    """Removes markdown code blocks if present."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
    return s.strip()

def normalize_speakers(conversation):
    """
    Standardizes speaker names to 'Agent' and 'Customer'.
    Heuristic: The first speaker is almost always the Agent in these logs.
    """
    if not conversation:
        return []

    # Detect the names used in this specific transcript
    speaker_map = {}

    # Heuristic: First person to speak is usually the Agent (greeting)
    first_speaker = conversation[0].get('speaker')
    if first_speaker:
        speaker_map[first_speaker] = "Agent"

    normalized_convo = []
    for turn in conversation:
        original_speaker = turn.get('speaker', 'Unknown')

        # If we haven't mapped this speaker yet and it's not the Agent
        if original_speaker not in speaker_map:
            # Assume anyone else is the Customer (or Supervisor, who acts as Agent)
            if "Supervisor" in original_speaker:
                speaker_map[original_speaker] = "Agent"
            elif original_speaker != "Agent":
                speaker_map[original_speaker] = "Customer"
            else:
                speaker_map[original_speaker] = "Agent"

        new_speaker = speaker_map.get(original_speaker, "Customer")

        normalized_convo.append({
            "speaker": new_speaker,
            "text": turn.get('text', '')
        })

    return normalized_convo

def parse_transcripts_with_gemini(transcript_data):
    model = genai.GenerativeModel('gemini-2.5-pro')
    parsed_trajectories = []

    print(f"Processing {len(transcript_data)} transcripts...")

    for i, t_data in enumerate(transcript_data):
        raw_convo = t_data.get('conversation', [])

        # --- FIX: NORMALIZE SPEAKERS HERE ---
        normalized_convo = normalize_speakers(raw_convo)

        conversation_text = ""
        for turn in normalized_convo:
            conversation_text += f"{turn['speaker']}: {turn['text']}\n"

        prompt = f"""
        Analyze this customer service transcript.
        Extract a list of (State, Action) pairs for every 'Agent' response.

        Allowed States: {json.dumps(DEFINED_STATES)}
        Allowed Actions: {json.dumps(DEFINED_ACTIONS)}

        Return strictly a JSON object with this structure:
        {{ "pairs": [ {{ "state": "...", "action": "..." }}, ... ] }}

        Transcript:
        {conversation_text}
        """

        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )

            raw_content = clean_json_string(response.text)
            result = json.loads(raw_content)

            data_list = result.get('pairs', [])
            traj = []

            for item in data_list:
                raw_action = item.get('action', '').strip()

                # Match Logic
                if raw_action in ACTION_FEATURE_MAP:
                    traj.append(np.array(ACTION_FEATURE_MAP[raw_action]))
                else:
                    formatted = raw_action.replace(" ", "_")
                    if formatted in ACTION_FEATURE_MAP:
                        traj.append(np.array(ACTION_FEATURE_MAP[formatted]))

            if traj:
                parsed_trajectories.append(traj)
                print(f"Transcript {i}: Parsed {len(traj)} steps.")
            else:
                print(f"Transcript {i}: No valid actions found.")

        except Exception as e:
            print(f"Transcript {i} FAILED: {e}")

    return parsed_trajectories

def solve_irl(trajectories):
    print(f"\n[Math] Running Inverse RL on {len(trajectories)} trajectories...")

    dim = 4
    expert_features = np.zeros(dim)
    total_steps = 0

    for traj in trajectories:
        for action_feats in traj:
            expert_features += action_feats
            total_steps += 1

    if total_steps == 0:
        print("No steps to analyze.")
        return np.zeros(dim)

    expert_features /= total_steps

    def nll(weights):
        possible_action_vectors = np.array(list(ACTION_FEATURE_MAP.values()))
        scores = np.dot(possible_action_vectors, weights)

        max_score = np.max(scores)
        exps = np.exp(scores - max_score)
        probs = exps / np.sum(exps)

        expected_features = np.dot(probs.T, possible_action_vectors)

        loss = np.sum((expert_features - expected_features)**2) + 0.01 * np.sum(weights**2)
        return loss

    res = minimize(nll, np.random.normal(0, 0.1, dim), method='BFGS')
    return res.x

def generate_report(weights):
    feature_names = ["Empathy", "Policy_Adherence", "Offering_Money", "Tech_Resolution"]
    print("\n" + "="*40 + "\n FINAL PREFERENCE WEIGHTS \n" + "="*40)
    for name, w in zip(feature_names, weights):
        print(f"Feature '{name}': {w:+.4f}")

if __name__ == "__main__":
    file_path = '/content/sampled_transcripts.json'

    # Handle the file if uploaded to the current directory
    if not os.path.exists(file_path):
        file_path = 'sampled_transcripts[1].json' # Fallback to local name

    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict): data = [data]

        trajs = parse_transcripts_with_gemini(data)

        if trajs:
            learned_weights = solve_irl(trajs)
            generate_report(learned_weights)
        else:
            print("\n[CONCLUSION] No trajectories parsed.")
    else:
        print(f"[ERROR] File not found: {file_path}")
