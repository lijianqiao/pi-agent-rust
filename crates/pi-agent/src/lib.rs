//! pi-agent: the agent loop and a stateful agent around it.
//!
//! Port of pi's `packages/agent`. Start with [`agent_loop`]: it is the whole agent, a plain
//! loop of "ask the model, run the tools, put the results back, ask again".

pub mod agent;
pub mod agent_loop;
pub mod types;

pub use agent::{Agent, AgentInitialState, AgentListener, AgentOptions, AgentState, WeakAgent};
pub use agent_loop::{
    agent_loop, agent_loop_continue, declare_tool_changes, run_agent_loop, run_agent_loop_continue,
    run_tool_call, AgentEventStream, RunToolCallOptions,
};
pub use types::*;
