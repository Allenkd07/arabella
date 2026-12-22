import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from app.core.config import Settings
from app.postprocess import pipeline
from app.postprocess.numbers import normalize_numbers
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


def _settings(**overrides) -> Settings:
    base = dict(database_url="sqlite://", stt_provider="gemini", gemini_api_key="k", gemini_model="m",
                stt_mode="VERBATIM")
    return Settings(_env_file=None, **base | overrides)  # ignore the developer's backend/.env


def test_unknown_settings_and_steps_are_rejected():
    with pytest.raises(ValueError, match="roman"):
        pipeline(["roman"])
    with pytest.raises(ValueError, match="transcript_script"):
        _settings(transcript_script="roman")
    with pytest.raises(ValueError, match="transcript_numbers"):
        _settings(transcript_numbers="words")


def test_settings_select_cleanup_steps():
    assert _settings().cleanup_steps == []
    assert _settings(transcript_script="mixed", transcript_numbers="normalized").cleanup_steps == ["mixed", "numbers"]


def test_pipeline_runs_steps_in_a_fixed_order():
    assert pipeline(["numbers", "mixed"])("Kal meeting hai at 5:00 P.M.") == "कल meeting है at 5 pm."


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("at 5:00 p.m. Please come", "at 5 pm. Please come"),
        ("at 5:00 p.m. please come", "at 5 pm please come"),
        ("meet at 5:00 p.m.", "meet at 5 pm."),
        ("7:30 A.M. tomorrow", "7:30 am tomorrow"),
        ("by 5pm, ok", "by 5 pm, ok"),
        ("11 PM", "11 pm"),
        ("5 बजे और 5:00 बजे", "5 बजे और 5 बजे"),
        ("I paid 2,500 rupees, then 2,50,000 and 1,000,000.", "I paid 2500 rupees, then 250000 and 1000000."),
        ("Rs.2,500 only", "Rs.2500 only"),
        ("3412, 6,41,321, 8,03,412, 9,06,315।", "3412, 641321, 803412, 906315।"),
        ("1,2,3", "1,2,3"),
        ("12,345,67", "12,345,67"),
        ("कल meeting है at 5 पी एम please", "कल meeting है at 5 pm please"),
        ("7:30 ए.एम. को", "7:30 am को"),
        ("leaves at seven thirty tomorrow", "leaves at 7:30 tomorrow"),
        ("Seven forty-five works", "7:45 works"),
        ("I paid two thousand five hundred rupees", "I paid 2500 rupees"),
        ("two hundred and fifty people, three lakh rupees", "250 people, 300000 rupees"),
        ("meet at five p.m. today", "meet at 5 pm today"),
        ("ten minutes and twenty-five percent", "10 minutes and 25 percent"),
        ("at nine o'clock", "at 9 o'clock"),
        ("five बजे", "5 बजे"),
        ("ten-twelve people, ten, eleven", "10-12 people, 10, 11"),  # separate numbers keep their separators
        ("तीन हजार चार सौ बारह और छः लाख एकतालीस हजार तीन सौ इक्कीस", "3412 और 641321"),
        ("साढ़े तीन बजे, सवा पांच बजे, पौने एक बजे, ढाई बजे", "3:30 बजे, 5:15 बजे, 12:45 बजे, 2:30 बजे"),
        ("साढे चार बजे, सा\u0922\u093cे पांच बजे, डे\u095d बजे", "4:30 बजे, 5:30 बजे, 1:30 बजे"),  # nukta written 3 ways
        ("पांच बजे पांच रुपये बारह लोग एक सौ बीस", "5 बजे 5 रुपये 12 लोग 120"),
        ("two twenty rupees", "2 20 rupees"),  # not a time before a non-time unit
        # दो after a number is "give" when it ends a sentence that names who receives.
        ("मुझे दो हजार दो", "मुझे 2000 दो"),
        ("राम को पांच सौ दो। फिर आना", "राम को 500 दो। फिर आना"),
        ("उसे दस दो ना", "उसे 10 दो ना"),
        ("मुझे दो हजार दो सौ दो", "मुझे 2200 दो"),
        # Otherwise it is part of the number: no recipient, more words after it, or a label before the number.
        ("दो हजार दो", "2002"),
        ("कमरा तीन सौ दो।", "कमरा 302।"),
        ("मुझे दो हजार दो में नौकरी मिली", "मुझे 2002 में नौकरी मिली"),
        ("उसे कमरा नंबर तीन सौ दो", "उसे कमरा नंबर 302"),
        ("मुझे बताया। साल दो हजार दो", "मुझे बताया। साल 2002"),
    ],
)
def test_normalize_numbers(raw, clean):
    assert normalize_numbers(raw) == clean


@pytest.mark.parametrize(
    "text",
    [
        "17:00 pm", "5:75 pm", "pick 1,2,3 now", "costs 1,500.50", "version 2.5 pm", "5 a month", "3:30 बजे",
        "10:00 बजे के बाद नहीं, 10:05",
        # Lone small number words, "hundred" without a count, and पी (Hindi "drank") not after a time.
        "the one I like", "two of us came", "five a month", "hundred people", "a thousand", "वो पी गया",
        "rock and roll",
        # A lone एक / दो is "a" / "give"; two small numbers together mean "a few"; सौ alone is left as written.
        "एक लड़का आया", "पानी दो", "मुझे एक दो", "दो चार दिन", "five-six people", "सौ रुपये",
    ],
)
def test_normalize_numbers_leaves_other_text_alone(text):
    expected = text.replace("10:00 बजे", "10 बजे")
    assert normalize_numbers(text) == expected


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
