import uuid

from app.schemas import AgentEvent, AgentEventType


def new_run_id() -> str:
    return uuid.uuid4().hex


async def emit(queue, event_type: AgentEventType, run_id: str, **payload) -> None:
    event = AgentEvent(type=event_type, run_id=run_id, **payload)
    await queue.put(event.model_dump(exclude_none=True))
