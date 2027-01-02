# Final Submission Addendum

**Prepared:** 2 January 2027  
**Project:** COCO-Based Text-to-Image Generation  
**Program:** ElevanceSkills Generative AI Internship  
**Repository:** https://github.com/Yash2822/text-to-image-generative-ai

## 1. Repository state after the report was prepared

The 40-page engineering report is dated 28 December 2026 and records `f0060fe24bd31489b891634a1e33ab3336eaa92d` as its final main commit. The live public `main` branch now points to `72537c24eb3a4f72bde4ed8ead5a2c6a179114c4`, committed 29 December 2026 with the message “Refresh final submission documentation and handover checklist.” The repository README and handover checklist were refreshed in that commit. The intervening change is documentation and handover synchronisation, not another model or application feature change.

The latest published GitHub release remains `v1.2.0`, published 20 December 2026. It is an immutable release snapshot and predates the merged Gradio Studio upgrade PR #28. This does not prevent submission: cite the public repository's `main` branch as the current source, and cite PR #28 as the application upgrade. A new release is optional and should not delay submission.

## 2. Current repository checks

- Repository is public: `Yash2822/text-to-image-generative-ai`.
- Latest `main` commit at the time of this addendum: `72537c24eb3a4f72bde4ed8ead5a2c6a179114c4` (29 December 2026).
- Successful CI is recorded on the application baseline `f0060fe24bd31489b891634a1e33ab3336eaa92d`: 383 tests passed on Windows and 383 on Ubuntu. The report itself is accurate that the PR #28 application-upgrade commit passed CI; the later `72537c2` and this addendum commit are documentation-only commits. No new CI run was returned for the addendum commit at the time of this check.
- The workflow runs on pushes and pull requests to `main`, using Python 3.10 and CPU PyTorch. It runs dependency checks, CLI help checks and pytest on both Ubuntu and Windows.
- Five open Dependabot PRs remain: #20 Gradio, #21 PyYAML, #22 PEFT, #23 Matplotlib and #24 Pillow. They are not internship deliverables. Do not merge them without running current cross-platform CI on each proposed dependency change.

## 3. Experimental interpretation to preserve

The evaluation retry archive was validated as a readable ZIP with 74 entries and no corrupt members. Its actual JSON reports give the COCO Text-GAN V2 baseline mean prompt-level CLIP cosine as `0.2247676` and the attention variant as `0.2016240` across the same eight prompts. The baseline scored higher on every prompt. These are semantic-alignment proxy results, not proof of perceptual quality; the visual samples remain poor and repetitive.

The same retry archive records Base SD 1.5 mean CLIP cosine `0.3142789` and COCO LoRA `0.3100748`, a difference of `-0.0042041` in favour of the base model. The appropriate conclusion remains that the LoRA did not demonstrate aggregate improvement. Do not claim that training improved the model.

The COCO audit assessment records all 118,287 train images and all 5,000 validation images decoded. The validation audit passed. The training audit correctly reports two invalid non-positive-height bounding-box annotations out of 860,001 object annotations, so describe train image integrity as passed with two annotation exceptions rather than calling the full train audit a pass.

## 4. Prepared submission package

The report package ZIP was checked successfully: it contains seven entries, all members passed ZIP CRC verification, and it includes the PDF report, editable DOCX, evidence assessment, handover checklist, README and SHA-256 manifest. It does not contain the two large source evidence ZIPs; the package README correctly instructs that they be retained separately.

The separately stored evaluation retry ZIP was checked successfully: 74 entries, no corrupt members. The materialised copy of the large COCO training/audit evidence archive did not expose a readable central directory in this verification environment, so this addendum does not certify that copy as a valid ZIP. The Library metadata shows the expected original archive was stored separately, but its integrity must be tested on the project machine before uploading. Do not upload any copy that fails the ZIP test.

## 5. Owner-side final actions

1. Run `python -m app.gradio_app` from the current `main` checkout.
2. Generate one image. Download the individual PNG and open it.
3. In **History & Downloads**, export the session ZIP, download it, extract it, and confirm it contains the expected PNG plus TXT and JSON metadata files.
4. From the project machine, validate the original COCO audit/evidence archive with `python -m zipfile -t <archive.zip>` or `7-Zip Test`. If it fails, recreate it from the original evidence folder and test again. Keep the retry ZIP unchanged.
5. Check the report's official cover details against the portal: exact author-name format, project title, institution if required, internship dates, mentor, signatures/declarations, file formats, size limits and task-wise attachments. Do not invent missing institutional details.
6. Compare every portal task description and rubric with `docs/internship_task_alignment.md`. Note that the portal-task order differs from some original engineering work-package numbering.
7. Upload the final PDF, requested evidence, and repository URL. Upload the DOCX only if the portal asks for an editable source. Use the active project demonstration URL only if the portal requires one; a Gradio share link is temporary and must be freshly generated immediately before evaluation.
8. Open the uploaded files through the portal, submit, and save the confirmation receipt or screenshot.

## 6. Completion boundary

The technical project can be considered frozen for submission. No additional GAN/LoRA training, architecture changes, dependency merges or cleanup are required. Keep datasets, checkpoints and original evidence archives until evaluation and acceptance are complete. Submission is complete only after the portal confirms receipt. Formal internship completion remains the evaluator's decision.
