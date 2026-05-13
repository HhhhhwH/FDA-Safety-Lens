import pytest

from app.services.query_builder import QueryBuilderTool, QueryBuildingError


class FakeQueryLLM:
    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, *args, **kwargs):
        class Response:
            content = (
                '{"endpoint":"/food/enforcement.json",'
                '"search":"product_description:\\"peanut butter\\"+AND+report_date:[20240101+TO+20251231]",'
                '"mode":"food",'
                '"label":"peanut butter"}'
            )

        return Response()


def test_query_builder_uses_llm_output(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", FakeQueryLLM)
    builder = QueryBuilderTool()
    query = builder.build("Generate a public safety brief for peanut butter", "food", "20240101", "20251231")
    assert query.endpoint == "/food/enforcement.json"
    assert 'product_description:"peanut butter"' in query.search
    assert "report_date:[20240101+TO+20251231]" in query.search


def test_query_builder_overrides_llm_mode_with_router_mode(monkeypatch):
    """If LLM returns a mismatched / invented mode, QueryBuilder must
    silently override with the router's mode + canonical endpoint.

    This was previously a strict-mismatch raise, but real-world LLMs
    occasionally invent modes (e.g. "exact" for foreign drug names).
    QueryBuilder's job is to build the search expression — re-classification
    is the router's responsibility.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

    class InventedModeLLM:
        def __init__(self, *args, **kwargs):
            pass

        def invoke(self, *args, **kwargs):
            class Response:
                content = (
                    '{"endpoint":"/drug/event.json",'
                    '"search":"patient.drug.medicinalproduct:loratadine",'
                    '"mode":"exact",'
                    '"label":"loratadine"}'
                )
            return Response()

    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", InventedModeLLM)
    builder = QueryBuilderTool()
    query = builder.build("loratadine adverse events", "drug")
    assert query.mode == "drug"  # router wins
    assert query.endpoint == "/drug/event.json"
    assert "loratadine" in query.search


def test_query_builder_rejects_invalid_search(monkeypatch):
    """An empty or URL-shaped search is still rejected — only the mode/endpoint
    coercion was relaxed. The search value remains a hard contract."""
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

    class BadSearchLLM:
        def __init__(self, *args, **kwargs):
            pass

        def invoke(self, *args, **kwargs):
            class Response:
                content = '{"endpoint":"/drug/event.json","search":"https://bad.example/query","mode":"drug","label":"x"}'
            return Response()

    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", BadSearchLLM)
    builder = QueryBuilderTool()
    with pytest.raises(QueryBuildingError):
        builder.build("x", "drug")


def test_query_builder_falls_back_without_llm_for_chinese_drug(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    builder = QueryBuilderTool()
    query = builder.build("氯雷他定", "drug")
    assert query.endpoint == "/drug/event.json"
    assert 'generic_name:"loratadine"' in query.search


def test_query_builder_falls_back_without_llm_for_brand(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    builder = QueryBuilderTool()
    query = builder.build("Ozempic safety", "drug")
    assert query.endpoint == "/drug/event.json"
    assert 'brand_name:"ozempic"' in query.search.lower()
    assert 'generic_name:"semaglutide"' in query.search.lower()


def test_query_builder_falls_back_without_llm_for_food_and_device(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    builder = QueryBuilderTool()
    food = builder.build("peanut butter recall", "food")
    device = builder.build("insulin pump device events", "device_event")
    assert 'product_description:"peanut butter"' in food.search
    assert 'device.generic_name:"insulin pump"' in device.search
