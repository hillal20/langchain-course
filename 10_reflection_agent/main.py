from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph, MessagesState

from chains import generate_chain, reflect_chain

REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessagesState):
    res = generate_chain.invoke({"messages": state["messages"]})
    return {"messages": [res]}


def reflection_node(state: MessagesState):
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}


builder = StateGraph(MessagesState)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)


def should_continue(state: MessagesState):
    # Check len of the actual messages list inside state
    if len(state["messages"]) > 10:
        return END
    return REFLECT


builder.add_conditional_edges(GENERATE, should_continue, {END: END, REFLECT: REFLECT})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    print("+++++++++++++++ hello from reflection agent +++++++++++++++++++++++++++")
    inputs = HumanMessage(content="""Make this tweet better:
@LangChainAI
— newly Tool Calling feature is seriously underrated.

After a long wait, it's here- making the implementation of agents across different models with function calling

Made a video covering their newest blog post
""")
    
    # FIX 1: Pass as a dictionary with "messages" key
    response = graph.invoke({"messages": [inputs]})
    
    # Print the final generated tweet
    print("\n--- Final Response ---")
    print(response["messages"][-1].content)