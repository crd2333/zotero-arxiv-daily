from .base import BaseRetriever, register_retriever
import arxiv
from arxiv import Result as ArxivResult
from ..protocol import Paper
from ..utils import extract_markdown_from_pdf, extract_tex_code_from_tar
import ast
import calendar
from datetime import datetime, timezone
import json
import multiprocessing
import os
from queue import Empty
import re
from tempfile import TemporaryDirectory
from time import sleep
from typing import Any, Callable, TypeVar
import feedparser
from loguru import logger
from omegaconf import ListConfig
import requests

T = TypeVar("T")

DOWNLOAD_TIMEOUT = (10, 60)
PDF_EXTRACT_TIMEOUT = 180
TAR_EXTRACT_TIMEOUT = 180


HTML_TAG_PATTERN = re.compile(
    r"</?(?:p|a|span|div|b|i|strong|em|br|hr|h[1-6]|ul|ol|li|sub|sup|table|tr|td|th)\b(?:\s+[^>]*)?/?>",
    flags=re.IGNORECASE,
)
ARXIV_HEADER_PATTERN = re.compile(
    r"^(?:arxiv:\s*\S+(?:\s+\[[^\]]*\])?)?\s*(?:announce\s+type:\s*[\w-]+)?\s*(?:abstract:\s*)?",
    flags=re.IGNORECASE,
)


def _parse_categories_from_string(raw_categories: str) -> list[str]:
    stripped = raw_categories.strip()
    if not stripped:
        return []

    # Accept serialized list values from environment variables,
    # e.g. '["cs.AI","cs.CV"]' or "['cs.AI','cs.CV']".
    if stripped.startswith("[") and stripped.endswith("]"):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(stripped)
                if isinstance(parsed, list):
                    return [str(category).strip() for category in parsed if str(category).strip()]
            except Exception:
                continue

        # Fallback for loosely formatted bracket strings.
        stripped = stripped[1:-1]

    if "," in stripped:
        return [item.strip().strip("\"'") for item in stripped.split(",") if item.strip()]

    if "+" in stripped:
        return [item.strip().strip("\"'") for item in stripped.split("+") if item.strip()]

    return [stripped.strip("\"'")]


def normalize_arxiv_categories(raw_categories: Any) -> list[str]:
    if raw_categories is None:
        raise ValueError("source.arxiv.category must be specified.")

    if isinstance(raw_categories, str):
        categories = _parse_categories_from_string(raw_categories)
    elif isinstance(raw_categories, (list, tuple, ListConfig)):
        categories = [str(category).strip() for category in raw_categories if str(category).strip()]
    else:
        raise TypeError(
            "source.arxiv.category must be a list of category strings, "
            "or a string such as '[\"cs.AI\",\"cs.CV\"]', 'cs.AI,cs.CV', or 'cs.AI+cs.CV'."
        )

    if len(categories) == 0:
        raise ValueError("source.arxiv.category must contain at least one category")

    return categories


def _download_file(url: str, path: str) -> None:
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        with open(path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def _run_in_subprocess(
    result_queue: Any,
    func: Callable[..., T | None],
    args: tuple[Any, ...],
) -> None:
    try:
        result_queue.put(("ok", func(*args)))
    except Exception as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _run_with_hard_timeout(
    func: Callable[..., T | None],
    args: tuple[Any, ...],
    *,
    timeout: float,
    operation: str,
    paper_title: str,
) -> T | None:
    start_methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in start_methods else start_methods[0])
    result_queue = context.Queue()
    process = context.Process(target=_run_in_subprocess, args=(result_queue, func, args))
    process.start()

    try:
        status, payload = result_queue.get(timeout=timeout)
    except Empty:
        if process.is_alive():
            process.kill()
        process.join(5)
        result_queue.close()
        result_queue.join_thread()
        logger.warning(f"{operation} timed out for {paper_title} after {timeout} seconds")
        return None

    process.join(5)
    result_queue.close()
    result_queue.join_thread()

    if status == "ok":
        return payload

    logger.warning(f"{operation} failed for {paper_title}: {payload}")
    return None


def _extract_text_from_pdf_worker(pdf_url: str) -> str:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.pdf")
        _download_file(pdf_url, path)
        return extract_markdown_from_pdf(path)


def _extract_text_from_html_worker(html_url: str) -> str | None:
    import trafilatura

    downloaded = trafilatura.fetch_url(html_url)
    if downloaded is None:
        raise ValueError(f"Failed to download HTML from {html_url}")
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    if not text:
        raise ValueError(f"No text extracted from {html_url}")
    return text


def _extract_text_from_tar_worker(source_url: str, paper_id: str, paper_title: str | None = None) -> str | None:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.tar.gz")
        _download_file(source_url, path)
        file_contents = extract_tex_code_from_tar(path, paper_id, paper_title=paper_title)
        if not file_contents or "all" not in file_contents:
            raise ValueError("Main tex file not found.")
        return file_contents["all"]


def _clean_abstract(summary_raw: str) -> str:
    cleaned = HTML_TAG_PATTERN.sub(" ", summary_raw).strip()
    cleaned = ARXIV_HEADER_PATTERN.sub("", cleaned).strip()
    cleaned = re.sub(r"^abstract:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    return " ".join(cleaned.split())


def _extract_authors(entry: Any) -> list[ArxivResult.Author]:
    author_str = getattr(entry, "author", "") or ""
    if not author_str and hasattr(entry, "authors") and entry.authors:
        author_str = ", ".join(
            a.get("name", "") if isinstance(a, dict) else getattr(a, "name", str(a))
            for a in entry.authors
        )
    author_names = [a.strip() for a in author_str.split(",") if a.strip()]
    if not author_names:
        author_names = ["Unknown"]
    return [ArxivResult.Author(name=name) for name in author_names]


def _parse_entry_time(struct_time: Any) -> datetime:
    if struct_time:
        try:
            return datetime.fromtimestamp(calendar.timegm(struct_time), tz=timezone.utc)
        except Exception:
            pass
    return datetime.min.replace(tzinfo=timezone.utc)


def _entry_to_arxiv_result(entry: Any) -> ArxivResult:
    raw_id = getattr(entry, "id", "") or ""
    paper_id = raw_id.removeprefix("oai:arXiv.org:")
    title_raw = getattr(entry, "title", "") or ""
    title = " ".join(title_raw.split())

    authors = _extract_authors(entry)
    summary = _clean_abstract(getattr(entry, "summary", "") or "")

    link = getattr(entry, "link", "") or f"https://arxiv.org/abs/{paper_id}"
    pdf_url = f"https://arxiv.org/pdf/{paper_id}"
    source_url = f"https://arxiv.org/src/{paper_id}"

    tags = getattr(entry, "tags", []) or []
    categories = [
        t.get("term") for t in tags
        if isinstance(t, dict) and t.get("term")
    ]
    # Prefer Atom's authoritative arxiv:primary_category field, with fallback to first category
    primary_category = ""
    arxiv_primary = getattr(entry, "arxiv_primary_category", None)
    if isinstance(arxiv_primary, dict):
        primary_category = arxiv_primary.get("term", "") or ""
    elif hasattr(arxiv_primary, "term"):
        primary_category = getattr(arxiv_primary, "term", "") or ""
    elif isinstance(arxiv_primary, str):
        primary_category = arxiv_primary

    if not primary_category and categories:
        primary_category = categories[0]

    published = _parse_entry_time(getattr(entry, "published_parsed", None))
    updated = _parse_entry_time(getattr(entry, "updated_parsed", None))
    comment = getattr(entry, "arxiv_comment", "") or ""
    journal_ref = getattr(entry, "arxiv_journal_reference", "") or getattr(entry, "arxiv_journal_ref", "") or ""
    doi = getattr(entry, "arxiv_doi", "") or ""

    links = [
        ArxivResult.Link(href=link, rel="alternate"),
        ArxivResult.Link(href=pdf_url, title="pdf", rel="related"),
        ArxivResult.Link(href=source_url, title="source", rel="related"),
    ]

    return ArxivResult(
        entry_id=link,
        updated=updated,
        published=published,
        title=title,
        authors=authors,
        summary=summary,
        comment=comment,
        journal_ref=journal_ref,
        doi=doi,
        primary_category=primary_category,
        categories=categories,
        links=links,
    )


@register_retriever("arxiv")
class ArxivRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        self.categories = normalize_arxiv_categories(self.config.source.arxiv.category)

    def _retrieve_raw_papers(self) -> list[ArxivResult]:
        include_cross_list = self.config.source.arxiv.get("include_cross_list", False)
        query_date = self.config.source.arxiv.get("query_date", None)
        if query_date:
            client = arxiv.Client(num_retries=10, delay_seconds=10)
            return self._retrieve_raw_papers_for_date(client, include_cross_list, str(query_date))

        query = "+".join(self.categories)
        rss_url = f"https://rss.arxiv.org/atom/{query}"

        # Get latest papers from arxiv RSS feed with retry
        retry_num = 5
        delay_time = 5
        feed = None
        for attempt in range(retry_num):
            feed = feedparser.parse(rss_url)
            status = getattr(feed, "status", None)
            bozo = getattr(feed, "bozo", False)
            bozo_exc = getattr(feed, "bozo_exception", None)
            feed_meta = getattr(feed, "feed", None)
            title = getattr(feed_meta, "title", "") if feed_meta else ""

            if title and "Feed error for query" in title:
                raise Exception(f"Invalid ARXIV_QUERY: {query}.")

            # Validate HTTP status and parser state before accepting the feed
            is_http_error = status is not None and status >= 400
            is_parser_error = bool(bozo and not getattr(feed, "entries", None))
            has_valid_feed = bool(feed_meta and title and not is_http_error and not is_parser_error)

            if has_valid_feed:
                break

            error_msg = f"status={status}" if status is not None else f"bozo_exception={bozo_exc}"
            if attempt < retry_num - 1:
                logger.warning(
                    f"Failed to fetch valid arxiv RSS feed ({error_msg}), retrying in {delay_time}s..."
                )
                sleep(delay_time)
        else:
            status = getattr(feed, "status", None)
            bozo_exc = getattr(feed, "bozo_exception", None)
            raise RuntimeError(
                f"Failed to fetch valid arxiv RSS feed from {rss_url} after {retry_num} attempts "
                f"(status={status}, bozo_exception={bozo_exc})"
            )

        allowed_announce_types = {"new", "cross"} if include_cross_list else {"new"}
        target_entries = [
            i for i in feed.entries
            if i.get("arxiv_announce_type", "new") in allowed_announce_types
        ]
        if self.config.executor.debug:
            target_entries = target_entries[:10]

        seen_paper_ids = set()
        raw_papers = []
        for entry in target_entries:
            raw_id = getattr(entry, "id", "") or ""
            paper_id = raw_id.removeprefix("oai:arXiv.org:")
            if paper_id and paper_id in seen_paper_ids:
                continue
            if paper_id:
                seen_paper_ids.add(paper_id)
            raw_papers.append(_entry_to_arxiv_result(entry))

        return raw_papers

    def _retrieve_raw_papers_for_date(
        self,
        client: arxiv.Client,
        include_cross_list: bool,
        query_date: str,
    ) -> list[ArxivResult]:
        try:
            target_date = datetime.strptime(query_date, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("source.arxiv.query_date must use YYYY-MM-DD format") from exc

        categories = self.categories
        if len(categories) == 0:
            raise ValueError("source.arxiv.category must contain at least one category")

        category_query = " OR ".join([f"cat:{category}" for category in categories])
        if len(categories) > 1:
            category_query = f"({category_query})"

        date_str = target_date.strftime("%Y%m%d")
        search_query = f"{category_query} AND submittedDate:[{date_str}0000 TO {date_str}2359]"
        logger.info(f"Retrieving arXiv papers for date {query_date} with query: {search_query}")

        search = arxiv.Search(
            query=search_query,
            max_results=1000,
            sort_by=arxiv.SortCriterion.LastUpdatedDate,
        )
        raw_papers = list(client.results(search))

        if not include_cross_list:
            raw_papers = [
                paper
                for paper in raw_papers
                if getattr(paper, "primary_category", None) in categories
            ]

        if self.config.executor.debug:
            raw_papers = raw_papers[:10]

        return raw_papers

    def convert_to_paper(self, raw_paper: ArxivResult) -> Paper:
        title = raw_paper.title
        authors = [a.name for a in raw_paper.authors]
        abstract = raw_paper.summary
        pdf_url = raw_paper.pdf_url
        full_text = extract_text_from_tar(raw_paper)
        if full_text is None:
            full_text = extract_text_from_html(raw_paper)
        if full_text is None:
            full_text = extract_text_from_pdf(raw_paper)
        return Paper(
            source=self.name,
            title=title,
            authors=authors,
            abstract=abstract,
            url=raw_paper.entry_id,
            pdf_url=pdf_url,
            full_text=full_text,
        )


def extract_text_from_html(paper: ArxivResult) -> str | None:
    html_url = paper.entry_id.replace("/abs/", "/html/")
    try:
        return _extract_text_from_html_worker(html_url)
    except Exception as exc:
        logger.warning(f"HTML extraction failed for {paper.title}: {exc}")
        return None


def extract_text_from_pdf(paper: ArxivResult) -> str | None:
    if paper.pdf_url is None:
        logger.warning(f"No PDF URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_pdf_worker,
        (paper.pdf_url,),
        timeout=PDF_EXTRACT_TIMEOUT,
        operation="PDF extraction",
        paper_title=paper.title,
    )


def extract_text_from_tar(paper: ArxivResult) -> str | None:
    source_url = paper.source_url()
    if source_url is None:
        logger.warning(f"No source URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_tar_worker,
        (source_url, paper.entry_id, paper.title),
        timeout=TAR_EXTRACT_TIMEOUT,
        operation="Tar extraction",
        paper_title=paper.title,
    )
