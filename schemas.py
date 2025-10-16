from typing import List
from pydantic import BaseModel, Field
class AgendaItem(BaseModel):
    name: str = Field(..., description="Agenda item name")
    points: List[str] = Field(..., description="Discussion points for this agenda")


class ActionItem(BaseModel):
    task: str = Field(..., description="Description of the action item")


class Summarize(BaseModel):
    summary: str = Field(..., description="Concise meeting summary (~100 words)")


class SummarizeResponse(BaseModel):
    summary: str = Field(..., description="Concise meeting summary (~100 words)")
    agendas: List[AgendaItem] = Field(..., description="List of agendas with discussion points and at least 3")
    action_items: List[ActionItem] = Field(..., description="List of to-do items from the meeting")