# Gradio Web Interface

## Installation

Install Gradio if you haven't already:

```bash
pip install gradio>=4.0.0
```

Or install all requirements:

```bash
pip install -r requirements.txt
```

## Running the Interface

Start the Gradio web interface:

```bash
python app.py
```

The interface will launch at `http://localhost:7860`

## Features

### 💬 Chat Interface
- Interactive chat-style Q&A
- Persistent conversation history
- Follow-up questions supported

### 🔍 Tool Selection
- Automatic tool routing (fact, evidence, cache, fast_fact)
- LLM-based selection with heuristic fallback

### 📊 Session Stats
- Fast facts stored counter
- Cache information (root question, follow-ups)
- Displayed after each response

### 🔄 Session Reset
- Clear conversation history
- Reset fast fact store and cache
- Start fresh session

### 📋 Evidence Display
- Formatted evidence snippets
- Speaker attribution
- Clean, readable layout

## Usage Tips

1. **Ask Initial Question:**
   ```
   Why did the customer call?
   ```

2. **Follow-up Questions:**
   ```
   What was the resolution?
   ```
   *(Uses fast fact retrieval from previous answer)*

3. **Numeric Queries:**
   ```
   How many calls were about billing?
   ```
   *(Routes to evidence tool - pipeline cannot calculate)*

4. **Reset Session:**
   - Click "🔄 Reset Session" button to start fresh

## Technical Details

- **Framework:** Gradio 4.0+
- **Theme:** Soft theme for better readability
- **Port:** 7860 (default)
- **Host:** 0.0.0.0 (accessible from network)

## Limitations

⚠️ **The pipeline cannot perform calculations or numeric aggregations.**

Numeric queries (how many, count, total, etc.) will retrieve relevant evidence but won't compute results.
