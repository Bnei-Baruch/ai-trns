"""
Where a piece of a kmedia lesson is: the timecode in the lesson's media of a clip cut from it, or of a quoted text.

Two kinds of query (a job of kind "locate", run by a transcribe worker: ai_trns.worker):
  clip  -- an audio / video clip and its file name. The name gives the date and usually the lesson's own file
           name (clip 01_2025-03-02_lesson_bs-shamati-003-asaga-ruchanit_n1_p1.mp4 = kmedia file
           heb_o_rav_2025-03-02_lesson_bs-shamati-003-asaga-ruchanit_n1_p1.mp3), so the lessons of that date are
           tried best named first. The clip's sound is compared with the lesson's (audiomatch: no GPU, ~10 ms);
           if no lesson's sound matches (a translation, another recording), the clip is transcribed and its words
           are looked for in the lessons' transcripts (textmatch).
  text  -- a text and a date: the text is looked for in the transcripts of that date's lessons (textmatch).
The clip is taken as one piece of the lesson: start = where its beginning is, end = start + its length; the
sound of its end is checked too (tail_score: low = the clip is not one piece).
Lesson transcripts are kept by kmedia file id (a file's content never changes): the next query on that date
does not transcribe them again.

kmedia.py   lessons of a date, the clip's name against their file names
audiomatch  clip sound -> offset in the lesson's sound (band energies, then the waveform)
textmatch   words -> where they are in a transcript
engine.py   a locate job: the query -> the result document
"""
