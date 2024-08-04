from enum import Enum, unique


@unique
class LanguageCode(str, Enum):
    """Mapping between language codes and their explicit name."""

    AF = "af"
    """Afrikaans"""
    AR = "ar"
    """Arabic"""
    AZ = "az"
    """Azerbaijani"""
    BE = "be"
    """Belarusian"""
    BG = "bg"
    """Bulgarian"""
    BN = "bn"
    """Bengali"""
    BS = "bs"
    """Bosnian"""
    CA = "ca"
    """Catalan"""
    CS = "cs"
    """Czech"""
    CY = "cy"
    """Welsh"""
    DA = "da"
    """Danish"""
    DE = "de"
    """German"""
    EL = "el"
    """Greek"""
    EN = "en"
    """English"""
    EO = "eo"
    """Esperanto"""
    ES = "es"
    """Spanish"""
    ET = "et"
    """Estonian"""
    EU = "eu"
    """Basque"""
    FA = "fa"
    """Persian"""
    FI = "fi"
    """Finnish"""
    FR = "fr"
    """French"""
    GA = "ga"
    """Irish"""
    GL = "gl"
    """Galician"""
    GU = "gu"
    """Gujarati"""
    HE = "he"
    """Hebrew"""
    HI = "hi"
    """Hindi"""
    HR = "hr"
    """Croatian"""
    HU = "hu"
    """Hungarian"""
    HY = "hy"
    """Armenian"""
    ID = "id"
    """Indonesian"""
    IS = "is"
    """Icelandic"""
    IT = "it"
    """Italian"""
    JA = "ja"
    """Japanese"""
    KA = "ka"
    """Georgian"""
    KK = "kk"
    """Kazakh"""
    KM = "km"
    """Khmer"""
    KN = "kn"
    """Kannada"""
    KO = "ko"
    """Korean"""
    KY = "ky"
    """Kyrgyz"""
    LT = "lt"
    """Lithuanian"""
    LV = "lv"
    """Latvian"""
    MK = "mk"
    """Macedonian"""
    ML = "ml"
    """Malayalam"""
    MN = "mn"
    """Mongolian"""
    MR = "mr"
    """Marathi"""
    MS = "ms"
    """Malay"""
    MT = "mt"
    """Maltese"""
    NB = "nb"
    """Norwegian Bokmål"""
    NE = "ne"
    """Nepali"""
    NL = "nl"
    """Dutch"""
    NN = "nn"
    """Norwegian Nynorsk"""
    PA = "pa"
    """Punjabi"""
    PL = "pl"
    """Polish"""
    PS = "ps"
    """Pashto"""
    PT = "pt"
    """Portuguese"""
    RO = "ro"
    """Romanian"""
    RU = "ru"
    """Russian"""
    SI = "si"
    """Sinhala"""
    SK = "sk"
    """Slovak"""
    SL = "sl"
    """Slovenian"""
    SQ = "sq"
    """Albanian"""
    SR = "sr"
    """Serbian"""
    SV = "sv"
    """Swedish"""
    SW = "sw"
    """Swahili"""
    TA = "ta"
    """Tamil"""
    TE = "te"
    """Telugu"""
    TH = "th"
    """Thai"""
    TR = "tr"
    """Turkish"""
    UK = "uk"
    """Ukrainian"""
    UR = "ur"
    """Urdu"""
    UZ = "uz"
    """Uzbek"""
    VI = "vi"
    """Vietnamese"""
    ZH = "zh"
    """Chinese"""


@unique
class FeatureKey(str, Enum):
    """Enum of typical feature types (e.g., LENGTH)."""

    LENGTH = "LENGTH"
    CASE = "CASE"


@unique
class FeatureValue(str, Enum):
    """Enum of typical feature values."""

    DIGIT = "DIGIT"
    LOWERCASE = "LOWERCASE"
    UPPERCASE = "UPPERCASE"
    ASCII = "ASCII"
    WHITESPACE = "WHITESPACE"
    VOWEL = "VOWEL"
    CONSONNANT = "CONSONNANT"


@unique
class Case(str, Enum):
    """Enum of case names."""

    UPPER = "UPPER"
    LOWER = "LOWER"


@unique
class Alphabet(str, Enum):
    """Enum of alphabet types."""

    LATIN = "LATIN"
    ARABIC = "ARABIC"
    CYRILLIC = "CYRILLIC"
    GREEK = "GREEK"
    HEBREW = "HEBREW"
    DEVANAGARI = "DEVANAGARI"
    HANGUL = "HANGUL"
    COPTIC = "COPTIC"
    ARMENIAN = "ARMENIAN"
    GEORGIAN = "GEORGIAN"
    ETHIOPIC = "ETHIOPIC)"
    THAANA = "THAANA"
    TIFINAGH = "TIFINAGH"


@unique
class CharacterType(str, Enum):
    """Enum of typical character types."""

    ALPHABETIC = "ALPHABETIC"
    NUMERIC = "NUMERIC"
    WHITESPACE = "WHITESPACE"
    PUNCTUATION = "PUNCTUATION"
    SPECIAL_CHARACTER = "SPECIAL_CHARACTER"
    EMOJI = "EMOJI"
    UNKNOWN = "UNKNOWN"


@unique
class SpecialToken(str, Enum):
    """Enum of special tokens used throughout CASPr."""

    OOV = "#<OOV>"
    """Out-of-vocabulary token."""


@unique
class TokenKey(str, Enum):
    """Enum of typical token types/keys encountered throughout CASPr."""

    CHARACTER = "CHARACTER"
    """A single character, e.g. 'a', '%', '1', '\n'

    It doesn't make a difference if a character is a digit, a letter, or punctuation.
    """

    NUMBER = "NUMBER"
    NON_ASCII = "NON_ASCII"
    LATIN_CHARACTER = "LATIN_CHARACTER"

    WHITESPACE = "WHITESPACE"
    """Token representing whitespaces or 'breaks' in text.

    Useful to represent simple whitespaces, but also line or page breaks, for instance.
    """

    WORD = "WORD"
    """A word token, meant to represent a complete word."""
    PHRASE = "PHRASE"
    """A multi-word phrase."""
    SUBWORD = "SUBWORD"
    """A sub-part of a word."""
    WINDOW = "WINDOW"
    """A window token is an arbitrary multi-character string.

    It differs from a phrase or subword in the sense that it is not intended to always
    be a part of a word, or a complete phrase. It may simply be a random window of
    characters that begin in the middle of one word and ends in the middle of another.
    """
    CONCEPT = "CONCEPT"
    """A concept is a placeholder that is meant to represent a generic idea.

    For instance, a `CONCEPT` token could be a token holding the `phone number` concept.
    Instead of its value being an actual phone number, its value is the concept.

    Concepts can also be abstract, for instance, they can represent a "greeting" or a
    "negative adjective".

    These tokens are helpful to create templated inputs when data is scarce or difficult
    to obtain due to privacy concerns. They can also be used as features.
    """
