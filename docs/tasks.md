# Tasks

Here are the explanations of various tasks that CASPr can solve. This is a combination of a
dataset and a target type.

- Language classification

Which language is this word/sentence written in?

- Language to language translation

i.e. FR to EN, word-based, sentence based

- Input reconstruction

Process the input and get the original tokens back (i.e. only really interesting with a mask)

- Next token prediction

given a sentence, which token is most likely to be next (i.e. I like to eat "bananas vs boats")

- Masked language model

mask part of the input and complete the task anyway

- Validity detection

Is this input valid language? Examples of non-valid inputs:

- random characters stringed together
- a valid sentence reversed
- a sentence with the words shuffled/reversed
- a sentence with the letters within the words are shuffled/reversed
- a sentence where random words are pieced together (i.e. word soup)
- two valid sentences where words are "zipped" together
- valid sentences were words are randomly dropped/replaced
- a valid sentence in the wrong language (i.e. a dutch sentence is not a valid french sentence)

- Sentiment analysis

on full sentences but also on words

- Word type detection

for instance:

- colors
- numbers
- cities/countries
- jobs
- fruits
- vegetables
- animals
- clothing
- types of buildings
- common first names
- common last names
- days of the week, months, seasons
- weather
- cars/bycicles/boat/truck
- body part / senses
- family / relationship / titles
- sports / hobbies
- greetings
- nationalities / languages (i.e. belgium, belgian)

- Part of speech detection

at sentence but also word level (i.e. learn a bunch of common nouns)

- singular / plural generation

from a word, generate the plural form (i.e. banana -> bananas)

- singular / plural detection (whether a noun is singular or plural)

- conjugation detection / generation

i.e. to do -- past indicative 1st person singular -> I did

- named entity recognition

- gender detection (i.e. for gendered languages, but also for non gendered languages, i.e. actor vs actress)

can be used to demonstrate teaching "gender neutrality", to push a model to be less biased
