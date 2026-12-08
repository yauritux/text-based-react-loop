import requests
import json
import re
import inspect
import tiktoken
from typing import List, Dict, Any, Callable

# ===================================================================
# 1. RAW LLM ClIENT (No SDK Abstractions)
# ===================================================================
class OllamaClient:
    """Handles raw HTTP communication with the local Ollama instance."""

    def __init__(self, model: str = "llama3.1", base_url: str = "http://localhost:11434"):
        self.model = model
        self.url = f"{base_url}/api/chat"
        # cl100k_base is OpenAI's tokenizer. It's not a 100% perfect match for Llama 3,
        # but it is the industry standard for estimating token counts in Python.
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
        """Sends a raw HTTP POST to Ollama and returns the assistant's message."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature}
        }

        response = requests.post(self.url, json=payload)
        response.raise_for_status()
        return response.json()["message"]["content"]

    def count_tokens(self, text: str) -> int:
        """Counts tokens using tiktoken."""
        return len(self.encoding.encode(text))

    def count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        """Estimates tokens for a list of messages (adding 4 tokens per message for overhead)."""
        return sum(self.count_tokens(msg["content"]) + 4 for msg in messages)


# ===================================================================
# 2. WORKING MEMORY (Sliding Window)
# ===================================================================
class WorkingMemory:
    """
    Manages the short-term context window.
    Implements a sliding window with LLM-based summarization when limits are approached.
    """

    def __init__(self, client: OllamaClient, max_tokens: int = 6000):
        self.client = client
        self.max_tokens = max_tokens
        self.messages: List[Dict[str, str]] = []

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        self._enforce_context_window()

    def _enforce_context_window(self):
        """If tokens exceed max, summarize the middle history."""
        current_tokens = self.client.count_messages_tokens(self.messages)

        if current_tokens > self.max_tokens and len(self.messages) > 3:
            print(f"\n[Memory] Token limit exceeded ({current_tokens}). Summarizing history...")

            # Keep the System Prompt (index 0) and the last 2 messages (latest action/observation)
            system_prompt = self.messages[0]
            recent_history = self.messages[-2:]
            history_to_summarize = self.messages[1:-2]

            # Create a summarization prompt
            summary_prompt = (
                "Summarize the following conversation history concisely. "
                "Focus on the user's original goal, the tools used, and the observations made. "
                "Do not include pleasantries.\n\n" +
                "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history_to_summarize])
            )

            # Call LLM to summarize (bypassing the memory manager to avoid recursion)
            summary_text = self.client.chat([{"role": "user", "content": summary_prompt}])

            # Rebuild the memory array
            self.messages = [
                system_prompt,
                {"role": "system", "content": f"[SUMMARIZED_HISTORY]: {summary_text}"},
                *recent_history
            ]
            print(f"[Memory] Summarization complete. New token count: {self.client.count_messages_tokens(self.messages)}")

    def get_messages(self) -> List[Dict[str, str]]:
        return self.messages


# ===================================================================
# 3. THE REACT ENGINE & PROMPTING
# ===================================================================
class ReActAgent:
    """
    The core orchestration loop.
    Demonstrates Few-Shot Prompting and Chain-of-Thought (CoT) via structured JSON output.
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.memory = WorkingMemory(client)
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.memory.add_message("system", self._build_system_prompt())

    def register_tool(self, name: str, description: str, func: Callable):
        """Registers a procedural memory skill and refreshes the system prompt so the LLM sees it."""
        self.tools[name] = {"func": func, "description": description}
        # The system prompt was built before this tool existed: rebuild it in place.
        self.memory.messages[0] = {"role": "system", "content": self._build_system_prompt()}

    @staticmethod
    def _format_signature(name: str, func: Callable) -> str:
        """Renders e.g. 'weather_api(city: str)' from the function's real signature."""
        params = []
        for p in inspect.signature(func).parameters.values():
            ann = p.annotation
            type_name = getattr(ann, "__name__", str(ann)) if ann is not inspect.Parameter.empty else "any"
            params.append(f"{p.name}: {type_name}")
        return f"{name}({', '.join(params)})"

    def _build_system_prompt(self) -> str:
        """
        Crafts the System Prompt with Few-Shot examples and strict ReAct JSON formatting.
        This forces the LLM to use Chain-of-Thought (the 'thought' key) before acting.
        """
        tools_desc = "\n".join(
            f"- {self._format_signature(name, t['func'])}: {t['description']}"
            for name, t in self.tools.items()
        ) or "(no tools registered)"

        system_prompt = f"""You are an expert AI assistant that solves problems using a ReAct (Reason + Act) framework. 
        You have access to the following tools:
        {tools_desc}

        You MUST output your response in a strict JSON format. No markdown, no extra text.
        The JSON must contain:
        1. "thought": Your Chain-of-Thought reasoning. What do you need to do next?
        2. "action": The name of the tool to use (or "finish" if you have the final answer).
        3. "action_input": A JSON object containing the input for the tool.

        If you are done and have the final answer, use:
        {{"thought": "I know the final answer.", "action": "finish", "action_input": {{"answer": "your final answer here"}}}}

        ### FEW SHOT EXAMPLES ###

        User: What is 15 multiplied by 7?
        Assistant: {{"thought": "I need to calculate 15 * 7. I will use the calculator tool.", "action": "calculator", "action_input": {{"operation": "multiply", "a": 15, "b": 7}}}}
        User: Observation: 105
        Assistant: {{"thought": "The calculator returned 105. I have the final answer.", "action": "finish", "action_input": {{"answer": "105"}}}}
        """

        return system_prompt

    def _parse_llm_output(self, text: str) -> Dict[str, Any]:
        """Extracts JSON from the LLM's response, handling markdown code blocks if present."""
        # Strip markdown formatting if the LLM gets chatty
        text = re.sub(r'^```json\s*|\s*```$', '', text.strip(), flags=re.MULTILINE)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Fallback if local model hallucinates non-JSON text
            print(f"[Error] LLM failed to output valid JSON. Raw output:\n{text}")
            return {"thought": "Error parsing", "action": "finish", "action_input": {"answer": "I encountered an internal error."}}

    def _execute_tool(self, action: str, action_input: Dict[str, Any]) -> str:
        """Executes the tool and returns the observation."""
        if action not in self.tools:
            return f"Error: Tool '{action}' does not exist."

        try:
            # Execute the registered Python function
            result = self.tools[action]["func"](**action_input)
            return str(result)
        except Exception as e:
            return f"Error executing tool: {str(e)}"

    def run(self, user_query: str, max_iterations: int = 5) -> str:
        """The main ReAct Loop."""
        print(f"\n{'='*20} NEW TASK {'='*20}")
        print(f"User: {user_query}")

        self.memory.add_message("user", user_query)

        for i in range(max_iterations):
            print(f"\n--- Iteration {i+1} ---")

            # 1. Get LLM response (Working Memory -> LLM)
            raw_response = self.client.chat(self.memory.get_messages())
            parsed = self._parse_llm_output(raw_response)

            print(f"Thought: {parsed.get('thought')}")
            print(f"Action: {parsed.get('action')}")

            # 2. Check for termination
            action = parsed.get("action")
            action_input = parsed.get("action_input") or {}

            if action == "finish":
                final_answer = action_input.get("answer", "No answer provided.")
                print(f"\n[SUCCESS] Final Answer: {final_answer}")
                return final_answer

            # 3. Execute Tool (Procedural Memory)
            observation = self._execute_tool(action, action_input)
            print(f"Observation: {observation}")

            # 4. Update Working Memory
            # We add the assistant's raw JSON and the tool's observation
            self.memory.add_message("assistant", raw_response)
            self.memory.add_message("user", f"Observation: {observation}")

        return "Max iterations reached. Task failed."


# ===================================================================
# 4. PROCEDURAL MEMORY (Dummy Tools)
# ===================================================================
def tool_calculator(operation: str, a: float, b: float) -> float:
    """A simple math tool."""
    if operation == "add": return a + b
    if operation == "subtract": return a - b
    if operation == "multiply": return a * b
    if operation == "divide": return a / b if b != 0 else "Error: Division by zero"
    return "Unknown operation"

def tool_weather_api(city: str) -> str:
    """A weather API tool."""
    # Simulating an API call
    mock_db = {"jakarta": "30C, Sunny", "london": "12C, Rainy", "new york": "22C, Cloudy"}
    return mock_db.get(city.lower(), f"Weather data not found for {city}")

# ===================================================================
# 5. EXECUTION
# ===================================================================
if __name__ == "__main__":
    # Initialize Client and Agent
    ollama = OllamaClient(model="llama3.1")
    agent = ReActAgent(ollama)

    # Register Procedural Memory (Skills)
    agent.register_tool("calculator", "Performs basic math. Input: operation (add/subtract/multiply/divide), a (number), b (number)", tool_calculator)
    agent.register_tool("weather_api", "Gets current weather. Input: city (string). You MUST use this tool instead of web search for getting weather information!", tool_weather_api)

    # Test 1: Simple Tool Use
    agent.run("What is the weather in Jakarta?")

    # Test 2: Multi-step reasoning (Requires chaining thoughts)
    agent.run("If it's raining in London, what is 50 multiplied by the temperature in Celcius?")

    # Test 3: Check for un-registered (unknown) tool
    agent.run("Please retrieve information about Jackie Chan from the internet, and help me to summarize his profile!")