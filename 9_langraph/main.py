from dotenv import load_dotenv
from langchain.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, END
from nodes import run_agent_reasoning_node, tools_node
from langchain_core.messages import ToolMessage 

load_dotenv()

AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1

# flow is the graph, we add nodes to it 
flow = StateGraph(MessagesState)
flow.add_node(AGENT_REASON, run_agent_reasoning_node)
flow.add_node(ACT, tools_node)

# we decide the entry point 
flow.set_entry_point(AGENT_REASON)

# a helper function to decide where the reasoning ends 
def should_continue(state: MessagesState) -> str:
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT

# we add edges 
flow.add_conditional_edges(AGENT_REASON, should_continue, {END: END, ACT: ACT})

# ⚠️ THIS IS THE MISSING LINE ⚠️
# After the tool acts, it MUST go back to the agent to generate the final answer
flow.add_edge(ACT, AGENT_REASON)


# this will draw the picture for the flow 
app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")
    
    # this will run the graph 
    res = app.invoke({"messages": [HumanMessage(content="What is the weather in Tokyo? List it and then triple it")]})
    
    # Iterate through ALL messages to see the full story
    for msg in res["messages"]:
        print(f"\n--- {type(msg).__name__} ---")
        
        # If it's a tool message, just print a short confirmation so it doesn't clutter the screen
        if isinstance(msg, ToolMessage):
            print("(Tool executed successfully. Data received.)")
            
        # If the AI is calling a tool, show what it's calling
        elif getattr(msg, "tool_calls", None):
            print(f"Tool Calls: {msg.tool_calls}")
            if msg.content:
                print(msg.content)
            
        # This will print the final, clean, human-readable answer from the AI
        else:
            print(msg.content)