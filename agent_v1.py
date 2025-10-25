import os
import operator
import subprocess
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage, AIMessage

load_dotenv()

# --- IMPORTANT ---
# Set your Google API key as an environment variable
# export GOOGLE_API_KEY="your_api_key_here"
# -----------------

if not os.environ.get("GOOGLE_API_KEY"):
    print("WARNING: GOOGLE_API_KEY environment variable not set.")
    # In a real app, you'd want to handle this more gracefully
    # For this example, we'll let it proceed, but it will fail at runtime.

# --- Tool Definitions ---
# We define our tools using the @tool decorator


@tool
def nmap_tool(ip_address: str) -> str:
    """
    Runs an nmap scan (-sV for service version detection) on a given IP address.
    *** WARNING: Only use this tool on systems you have explicit written permission to scan. ***
    """
    print(f"--- Calling Nmap Tool on {ip_address} ---")
    if not ip_address:
        return "Error: IP address cannot be empty."

    # Using 'localhost' or '127.0.0.1' is a safe way to test this tool.
    # We add '-Pn' to skip host discovery, which is often blocked.
    # We add '-T4' for a faster scan.
    command = ["nmap", "-sV", "-Pn", "-T4", ip_address]

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=300)  # 5-minute timeout for the scan
        if result.stderr:
            return f"Nmap command finished with errors: {result.stderr}\nOutput: {result.stdout}"
        return f"Nmap scan results for {ip_address}:\n{result.stdout}"
    except FileNotFoundError:
        return "Error: 'nmap' command not found. Please ensure nmap is installed and in your system's PATH."
    except subprocess.CalledProcessError as e:
        return f"Error executing nmap: {e}\nOutput: {e.stdout}\nError: {e.stderr}"
    except subprocess.TimeoutExpired:
        return f"Error: Nmap scan for {ip_address} timed out."


@tool
def searchsploit_tool(query: str) -> str:
    """
    Searches the local Exploit-DB database using 'searchsploit' for a specific service, version, or keyword.
    *** WARNING: This tool is for vulnerability research. Do not attempt to use exploits on unauthorized systems. ***
    """
    print(f"--- Calling Searchsploit Tool with query: '{query}' ---")
    if not query:
        return "Error: Search query cannot be empty."

    command = ["searchsploit", query]

    try:
        # It's a good idea to run `searchsploit -u` first to update the database
        # We won't do it here to keep the tool fast, but mention it.
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        if not result.stdout:
            return f"Searchsploit found no results for: '{query}'"
        return f"Searchsploit results for '{query}':\n{result.stdout}"
    except FileNotFoundError:
        return "Error: 'searchsploit' command not found. Please ensure searchsploit is installed and in your system's PATH."
    except subprocess.CalledProcessError as e:
        # searchsploit returns a non-zero exit code if no results are found
        if "No EDB-ID's Found" in e.stdout or "No EDB-ID's Found" in e.stderr:
            return f"Searchsploit found no results for: '{query}'"
        return f"Error executing searchsploit: {e}\nOutput: {e.stdout}\nError: {e.stderr}"


# --- Graph State Definition ---
# This is the "memory" of our agent.


class AgentState(TypedDict):
    """
    Represents the state of our agent.

    Attributes:
        messages: The list of messages (chat history)
    """

    messages: Annotated[list, operator.add]


# --- Graph Node Definitions ---


def call_model(state: AgentState):
    """
    The "brain" of the agent. Calls the LLM (Gemini) with the current
    message history and appends the LLM's response.
    """
    print("--- Calling LLM ---")
    messages = state["messages"]

    # Initialize the LLM and bind the tools
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    llm_with_tools = llm.bind_tools([nmap_tool, searchsploit_tool])

    # Invoke the model
    try:
        response = llm_with_tools.invoke(messages)
    except Exception as e:
        print(f"Error calling Gemini: {e}")
        # Add an error message to the state to avoid loops
        response = AIMessage(content=f"Error occurred calling LLM: {e}")

    # Append the AI's response to the message list
    return {"messages": [response]}


def call_tools(state: AgentState):
    """
    Executes the tools called by the LLM.
    """
    print("--- Executing Tools ---")
    # Get the last message, which should be the AI's tool call
    last_message = state["messages"][-1]

    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        # This shouldn't happen if the graph is correct, but it's good to check
        return

    tool_messages = []
    # Loop through all tool calls requested by the LLM
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        # Find the correct tool function
        if tool_name == "nmap_tool":
            tool_function = nmap_tool
        elif tool_name == "searchsploit_tool":
            tool_function = searchsploit_tool
        else:
            # Tool not found
            print(f"Error: Tool '{tool_name}' not found.")
            tool_messages.append(ToolMessage(content=f"Error: Tool '{tool_name}' not found.", tool_call_id=tool_call["id"]))
            continue

        # Call the tool and capture the output
        try:
            tool_output = tool_function.invoke(tool_args)
            tool_messages.append(ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"]))
        except Exception as e:
            print(f"Error executing tool {tool_name}: {e}")
            tool_messages.append(ToolMessage(content=f"Error executing tool {tool_name}: {e}", tool_call_id=tool_call["id"]))

    # Return the list of tool outputs
    return {"messages": tool_messages}


# --- Graph Edge Logic ---


def should_continue(state: AgentState):
    """
    Conditional edge: Decides whether to continue calling tools or to end.
    """
    last_message = state["messages"][-1]

    # If the last message is an AI message with tool calls,
    # then we should execute the tools.
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "call_tools"

    # Otherwise, the LLM has provided a final answer, so we end.
    return "end"


# --- Build the Graph ---

print("Building the agent graph...")

# Initialize the graph
workflow = StateGraph(AgentState)

# Add the nodes
workflow.add_node("agent", call_model)
workflow.add_node("tools", call_tools)

# Set the entry point
workflow.set_entry_point("agent")

# Add the conditional edge
workflow.add_conditional_edges(
    "agent",  # The node to branch from
    should_continue,  # The function to decide the branch
    {"call_tools": "tools", "end": END},  # If "call_tools", go to the 'tools' node  # If "end", finish the graph
)

# Add the edge from 'tools' back to 'agent'
workflow.add_edge("tools", "agent")

# Compile the graph into a runnable app
app = workflow.compile()

# --- Run the Agent ---


def run_agent(query: str):
    """
    Runs the agent with a specific user query.
    """
    print(f"\n--- Starting Agent for query: '{query}' ---")

    # Define the initial system prompt and user message
    system_message = SystemMessage(
        content=(
            "You are a helpful cybersecurity assistant. Your goal is to use the "
            "provided tools (nmap, searchsploit) to identify services on a target IP "
            "and find known vulnerabilities for those services. "
            "First, you must use nmap to find open ports and services. "
            "Second, analyze the nmap output and use searchsploit to find "
            "vulnerabilities for the *specific versions* of the services you found. "
            "Finally, summarize all your findings for the user. "
            "*** ETHICAL HACKING WARNING: You must state that these tools should "
            "only be used on systems with explicit, written authorization. ***"
        )
    )

    user_message = HumanMessage(content=query)

    # Set the initial state
    inputs = {"messages": [system_message, user_message]}

    # Stream the agent's execution steps
    try:
        for event in app.stream(inputs, {"recursion_limit": 10}):
            # The 'event' dictionary has keys matching the node names
            if "agent" in event:
                print("\n--- Agent Step ---")
                print(event["agent"]["messages"][-1].content)
                if event["agent"]["messages"][-1].tool_calls:
                    print("Tools called:", event["agent"]["messages"][-1].tool_calls)

            elif "tools" in event:
                print("\n--- Tools Step ---")
                for tool_msg in event["tools"]["messages"]:
                    print(f"Tool Result (ID: {tool_msg.tool_call_id}):\n{tool_msg.content}")

        # The final state is not part of the stream, so we get it here
        final_state = app.invoke(inputs, {"recursion_limit": 10})
        print("\n--- Agent Run Finished ---")
        # The final answer is the last message in the state
        final_answer = final_state["messages"][-1].content
        print(f"\nFinal Answer:\n{final_answer}")

    except Exception as e:
        print(f"\nAn error occurred during agent execution: {e}")
        print("This may be due to the GOOGLE_API_KEY not being set or invalid.")


# --- Example Usage ---
if __name__ == "__main__":
    #
    # *** IMPORTANT ***
    # Change "127.0.0.1" to an IP you are AUTHORIZED to scan.
    # Scanning "127.0.0.1" (your own machine) is generally safe.
    #

    # To test nmap failure, you can use an invalid IP:
    # run_agent("Scan the IP 'invalid-ip' and find vulnerabilities.")

    # To test searchsploit failure, you can use a query that finds nothing:
    # run_agent("Find vulnerabilities for 'NonExistentSoftware 1.2.3'")

    # To run a real (but safe) scan:
    print("Starting a test scan on 127.0.0.1 (localhost).")
    print("This may take a few minutes depending on your machine...")
    run_agent("Please perform a vulnerability scan on 127.0.0.1")
