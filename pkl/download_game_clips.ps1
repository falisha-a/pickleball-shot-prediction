# Download one 1080p clip per game id. Run from D:\pickleball-shot-prediction\pkl
#   powershell -ExecutionPolicy Bypass -File download_game_clips.ps1
# Writes clips\<game>.mp4 and clips\clips_index.csv (game_id, local_file, file_start_sec, ...).
# contact_sec in shots.csv stays in YouTube seconds: local time in the clip + file_start_sec.

$ErrorActionPreference = "Continue"
$ytdlp  = "$env:LOCALAPPDATA\Microsoft\WinGet\Links\yt-dlp.exe"
if (-not (Test-Path $ytdlp)) { $ytdlp = ".\yt-dlp.exe" }
$ffmpeg = "D:\pickleball-shot-prediction\pkl\ffmpeg-9.1-essentials_build\ffmpeg-9.1-essentials_build\bin"
$out    = "clips"
$fmt    = "bv*[height<=1080]+ba/b[height<=1080]"
$pre    = 20      # seconds of padding before the game start
$post   = 30      # seconds of padding after the game end
New-Item -ItemType Directory -Force -Path $out | Out-Null

# game_id, youtube_id, start_sec, end_sec (YouTube seconds), note
# end = -1 means "to the end of the video"; start = 0 and end = -1 means the whole video
$games = @(
  # --- checked against the video (scoreboard / taps) ---
  @("G4",  "yLAuSzRr9ls",    0, 1295, "ok"),
  @("G5",  "yLAuSzRr9ls", 1295, 2140, "ok"),
  @("G6",  "yLAuSzRr9ls", 2140, 3350, "ok"),
  @("G7",  "Gqq8hBZtghs",    0,  995, "ok"),
  @("G8",  "Gqq8hBZtghs",  995, 2195, "ok"),
  @("G9",  "Gqq8hBZtghs", 2200, 3505, "ok"),
  @("G10", "Gqq8hBZtghs", 3505, 4350, "ok"),
  @("G11", "oWhZ094GWCU",    0, 1143, "end uncertain"),
  @("G12", "oWhZ094GWCU", 1143,   -1, "start from link, end = video end"),
  # --- start from the ?t= in the link, end guessed (next game or +30 min) ---
  @("G1",  "r_35A7D1CQc", 26520, 28205, "end = next game start"),
  @("G2",  "r_35A7D1CQc", 28205, 29693, "end = next game start"),
  @("G3",  "r_35A7D1CQc", 29693, 31500, "end guessed (+30 min)"),
  @("G13", "TF81Zz1k26I", 11704, 13500, "end guessed (+30 min)"),
  @("G14", "f_UBwV5uZxo", 36298, 37321, "end = next game start"),
  @("G15", "f_UBwV5uZxo", 37321, 39100, "end guessed (+30 min)"),
  @("G22", "MCHe0W5AL-M", 10696, 12500, "end guessed (+30 min)"),
  @("G23", "zDgby2rjYyk",   801, 2600, "end guessed (+30 min)"),
  @("G51", "186mnpAt-UE",   272,   -1, "video may be unavailable"),
  # --- no start time known: whole video, several games share one file ---
  @("G28",         "Y0AKnFeZFAw", 0, -1, "whole video"),
  @("G32_G33",     "1reuWeDWDHo", 0, -1, "whole video"),
  @("G35",         "6DStadSup8g", 0, -1, "whole video"),
  @("G36_G37",     "21UyjVvuBQs", 0, -1, "whole video"),
  @("G38_G39_G40", "5D-7CvJC160", 0, -1, "whole video"),
  @("G41_G42_G43", "cI3CyIzlV7A", 0, -1, "whole video"),
  @("G52_G53",     "186mnpAt-UE", 0, -1, "whole video, may be unavailable"),
  @("G55",         "kRlz4R22Lak", 0, -1, "whole video"),
  @("G56_G57_G58", "pOnLvEwuAa0", 0, -1, "whole video"),
  @("G16_G18",     "",            0, -1, "SKIP: G16 is on MCHe0W5AL-M and G18 on f_UBwV5uZxo, but their start times are unknown (long livestreams)")
)

$index = @()
foreach ($g in $games) {
  $gid, $vid, $s, $e, $note = $g
  if ($vid -eq "") { Write-Host "Skipping $gid : $note"; continue }
  $file = "$out\$gid.mp4"
  $start = [Math]::Max(0, $s - $pre)
  $ytargs = @("-f", $fmt, "--merge-output-format", "mp4", "--ffmpeg-location", $ffmpeg, "-o", $file)
  if ($s -gt 0 -or $e -gt 0) {
    $end = if ($e -gt 0) { "$($e + $post)" } else { "inf" }
    # exact cut (re-encodes the cut points) so file_start_sec is exact
    $ytargs += @("--download-sections", "*$start-$end", "--force-keyframes-at-cuts")
  } else { $start = 0 }
  if (Test-Path $file) { Write-Host "$file exists, skipping download" }
  else {
    Write-Host "=== $gid  ($vid  $start .. $e)  $note"
    & $ytdlp @ytargs "https://youtu.be/$vid"
    # if YouTube asks you to sign in, add:  "--cookies-from-browser", "chrome"
  }
  $index += [pscustomobject]@{ game_id = $gid; youtube_id = $vid; local_file = "$gid.mp4";
                               file_start_sec = $start; game_start_sec = $s; game_end_sec = $e; note = $note }
}
$index | Export-Csv -NoTypeInformation -Path "$out\clips_index.csv"
Write-Host "Done. See $out\clips_index.csv"
