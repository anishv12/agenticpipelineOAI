import os
import re
import json

# --------------------------------------------------------
# 1. DIRECTORY STRUCTURE DEFINITIONS
# --------------------------------------------------------

PROJECT_STRUCTURE = {
    "triplet_pipeline": [
        "__init__.py",
        "config.py"
    ],
    "triplet_pipeline/embeddings": [
        "__init__.py",
        "mpnet_encoder.py",
        "transcript_ranker.py"
    ],
    "triplet_pipeline/data": [
        "__init__.py",
        "triplet_loader.py",
        "node_types.py",
        "transcript_metadata.py"
    ],
    "triplet_pipeline/graph": [
        "__init__.py",
        "mst_builder.py",
        "graph_formatter.py"
    ],
    "triplet_pipeline/llm": [
        "__init__.py",
        "gemini_summarizer.py",
        "groq_answerer.py"
    ],
    "triplet_pipeline/pipeline": [
        "__init__.py",
        "pipeline_runner.py"
    ],
    "triplet_pipeline/utils": [
        "__init__.py",
        "file_io.py"
    ]
}

# --------------------------------------------------------
# 2. FUNCTION TO CREATE THE DIRECTORY STRUCTURE
# --------------------------------------------------------

def create_project_structure():
    print("\n🔧 Creating project structure...\n")

    for folder, files in PROJECT_STRUCTURE.items():
        os.makedirs(folder, exist_ok=True)
        for file in files:
            file_path = os.path.join(folder, file)
            if not os.path.exists(file_path):
                with open(file_path, "w") as f:
                    f.write("")  # leave blank
            print(f"Created: {file_path}")

    print("\n✅ Project structure created successfully.\n")


# --------------------------------------------------------
# 3. FUNCTION TO RUN THE PIPELINE (import after creation)
# --------------------------------------------------------

def run_pipeline_for_questions(questions):
    # Import AFTER directories are created  
    from triplet_pipeline.pipeline.pipeline_runner import run_pipeline

    os.makedirs("answers", exist_ok=True)

    for q in questions:
        print(f"\n🚀 Processing question: {q}\n")

        config = {
            # INPUTS FOR YOUR PIPELINE
            "query": q,
            "k": 50,

            # --- CHANGE THESE PATHS FOR YOUR ENVIRONMENT ---
            "vectors": "/kaggle/input/triplet/triplet_vectors.npy",
            "metadata": "/kaggle/input/triplet/df_output.json",

            "snippet_vectors": "/kaggle/input/triplet/turns_embeddings_combined.npy",
            "snippet_metadata": "/kaggle/input/triplet/metadata_combined.json",

            "node_types": "/kaggle/input/triplet/all_nodes_with_types_updated.parquet",
            "transcript_json": "/kaggle/input/inputdataset/InterIIT Tech Meet - Full Dataset - Observe.AI/final_transcripts.json",
            "useless_csv": "/kaggle/input/triplet/removed_transcript_ids.csv",
        }

        # RUN PIPELINE
        summaries, answer = run_pipeline(config)

        # SAFE FILE NAME
        fname = re.sub(r"[^\w\s-]", "", q)[:50].replace(" ", "_") + ".txt"
        path = os.path.join("answers", fname)

        with open(path, "w", encoding="utf-8") as f:
            f.write("=== GROUP SUMMARIES ===\n")
            f.write(json.dumps(summaries, indent=2))
            f.write("\n\n=== FINAL ANSWER ===\n")
            f.write(answer)

        print(f"💾 Saved result to: {path}")

    print("\n🎉 ALL QUESTIONS PROCESSED.\n")


# --------------------------------------------------------
# 4. MAIN PROGRAM ENTRY POINT
# --------------------------------------------------------

if __name__ == "__main__":
    # Step 1: Create project structure
    create_project_structure()

    # Step 2: List of questions you want to answer
    questions = [
        "What would have happened if the agent offered a 50% discount instead of 10%?",
        "How could the agent reduce customer frustration in this situation?",
        "What patterns appear across multiple transcripts related to billing issues?"
    ]

    # Step 3: Run pipeline on each question
    run_pipeline_for_questions(questions)
