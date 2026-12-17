# Privacy Policy

This policy covers **rclone-penaltyvisual**, a Google OAuth client used only by
the maintainer of this repository.

## What it does

The client lets [rclone](https://rclone.org) copy the PenaltyVisual project
data (datasets, diagnostics and model checkpoints) between the maintainer's
own machines and the maintainer's own Google Drive, through
`scripts/data/sync_data.sh`.

## Data accessed

- It accesses only the Google Drive of the account that signs in, which is the
  maintainer's own account. It is not offered to other users.
- Files are read and written only to copy them between the maintainer's machines
  and that Drive.

## Data collected and shared

- No personal data is collected, stored elsewhere, sold or shared with third
  parties.
- The OAuth token stays in the local rclone configuration of the maintainer's
  machines.

## Revoking access

Access can be revoked at any time from
[Google Account → Third-party connections](https://myaccount.google.com/connections).

## Contact

Questions can be opened as an issue on this repository.
