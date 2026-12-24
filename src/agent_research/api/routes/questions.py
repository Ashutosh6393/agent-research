from fastapi import APIRouter, Request, Response

from agent_research.api.errors import error_response
from agent_research.api.routes.research import Key, Owner, Store, limit_error, queue_research, submission_error
from agent_research.llm.router import ModelRouter
from agent_research.observability.runtime import observer
from agent_research.reliability.journal import ExecutionJournal, SubmissionConflict
from agent_research.research.schemas.question import QuestionRequest
from agent_research.research.services.question import (
    BudgetTooLow, QuestionDeclined, QuestionResult, QuestionStopped, answer_question,
)

router = APIRouter()


@router.post("/api/v1/questions", responses={202: {"description": "A research job was queued."}})
def ask(request: Request, response: Response, data: QuestionRequest, owner: Owner, store: Store, key: Key):
    if (blocked := limit_error(request, owner)) is not None:
        return blocked
    models: ModelRouter | None = request.app.state.question_router
    result = QuestionResult()
    try:
        research = store.validate_request(data.as_research())
        # A retry must return its saved job before anything can spend money or change the route.
        saved = ExecutionJournal(store).find(owner, key, research)
        if saved is None:
            with observer().span("question.route") as span:
                try:
                    if data.mode == "auto" and models is not None:
                        result = answer_question(models, research)
                except QuestionStopped as stopped:
                    span.set(route_choice=stopped.route)
                    observer().count_question(stopped.route, stopped.result.costs)
                    raise
                direct = result.answer is not None
                span.set(route_choice="direct" if direct else "research")
                # A job keeps the cost of the calls that led to it.
                observer().count_question("direct" if direct else "research", result.costs if direct else ())
    except BudgetTooLow:
        return error_response(request, 422, "budget_too_low", "The budget is too low to answer this question.")
    except QuestionDeclined:
        return error_response(request, 422, "question_declined", "This question could not be answered.")
    except (SubmissionConflict, ValueError) as error:
        return submission_error(request, error)
    if result.answer is not None:
        return {"route": "direct", "answer": result.answer}
    job = queue_research(request, owner, store, key, research, prior=result.attempts)
    if isinstance(job, Response):
        return job
    response.status_code = 202
    return {"route": "research", **job}
