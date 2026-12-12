import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from app.core.config import Settings
from app.postprocess import get_transform
from app.postprocess.script import default_lexicon, parse_lexicon, to_mixed_script
from app.stt.base import SpeechToTextProvider, SpeechToTextSession, TranscriptEvent
from app.stt.postprocessed import PostProcessedProvider


def test_lexicon_file_loads_without_conflicts():
    lexicon = default_lexicon()
    assert lexicon.roman_to_hindi["hai"] == "है"
    assert "is" in lexicon.ambiguous


def test_lexicon_rejects_a_spelling_with_two_meanings():
    with pytest.raises(ValueError, match="already maps"):
        parse_lexicon("hi\tकल\tkal\nhi\tकाल\tkal\n")


def test_devanagari_english_words_become_latin_and_punctuation_is_kept():
    assert to_mixed_script("मैंने ऑर्डर कैंसिल कर दिया।") == "मैंने order cancel कर दिया।"
    assert to_mixed_script("आज ऑफिस में बहुत काम है, मैं घर लेट आऊंगा") == "आज office में बहुत काम है, मैं घर late आऊंगा"


def test_nukta_spelling_variants_match():
    assert to_mixed_script("ऑफ़िस") == "office"


def test_romanized_hindi_words_become_devanagari():
    assert to_mixed_script("Kal meeting hai at 5 pm. Please sab log time pe aana.") == (
        "कल meeting है at 5 pm. Please सब लोग time पे आना."
    )


def test_ambiguous_words_convert_only_inside_romanized_hindi():
    assert to_mixed_script("is project ka deadline next Monday hai") == "इस project का deadline next Monday है"
    english = "Our team is shipping the payment feature, so log in to me."
    assert to_mixed_script(english) == english


def test_one_unambiguous_word_in_a_long_english_sentence_is_left_alone():
    english = "Please remind me to call the electrician about the kal account after lunch today"
    assert to_mixed_script(english) == english


def test_other_scripts_and_unknown_words_are_untouched():
    assert to_mixed_script("ഞാൻ നാളെ ഓഫീസിൽ വരില്ല.") == "ഞാൻ നാളെ ഓഫീസിൽ വരില്ല."
    assert to_mixed_script("मुझे कल सुबह दिल्ली जाना है") == "मुझे कल सुबह दिल्ली जाना है"


def test_unknown_script_setting_is_rejected():
    with pytest.raises(ValueError):
        get_transform("roman")
    with pytest.raises(ValueError, match="transcript_script"):
        Settings(
            database_url="sqlite://", stt_provider="gemini", gemini_api_key="k", gemini_model="m",
            stt_mode="VERBATIM", transcript_script="roman",
        )


class _Session(SpeechToTextSession):
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    async def send_audio(self, pcm: bytes) -> None:
        self.sent.append(pcm)

    async def end_audio(self) -> None:
        pass

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        yield TranscriptEvent(type="interim", text="मैंने ऑर्डर", language="hi-IN")
        yield TranscriptEvent(type="final", text="मैंने ऑर्डर कैंसिल किया", language="hi-IN")


class _Provider(SpeechToTextProvider):
    def __init__(self) -> None:
        self.session = _Session()

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[_Session]:
        yield self.session


def test_postprocessed_provider_rewrites_interim_and_final_events_and_forwards_audio():
    inner = _Provider()

    async def go() -> list[TranscriptEvent]:
        async with PostProcessedProvider(inner, to_mixed_script).open_session() as session:
            await session.send_audio(b"\x00\x00")
            await session.end_audio()
            return [event async for event in session.events()]

    events = asyncio.run(go())
    assert [(e.type, e.text, e.language) for e in events] == [
        ("interim", "मैंने order", "hi-IN"),
        ("final", "मैंने order cancel किया", "hi-IN"),
    ]
    assert inner.session.sent == [b"\x00\x00"]


def test_a_failing_clean_up_passes_the_engine_text_through():
    def broken(text: str) -> str:
        raise RuntimeError("bad word list")

    async def go() -> list[str]:
        async with PostProcessedProvider(_Provider(), broken).open_session() as session:
            return [event.text async for event in session.events()]

    assert asyncio.run(go()) == ["मैंने ऑर्डर", "मैंने ऑर्डर कैंसिल किया"]
