# A headless Zero 2 W

A Zero 2 W with nothing plugged into it still loads drivers for a camera, a
video codec, Bluetooth and audio. Every boot it also starts a login on the
HDMI console, cloud-init, and timers for the package lists and the man-page
index. Turning those off leaves the board about 6–10 MB more available
memory and cuts the boot from 40 s to 31. The
[README](../README.md#which-model-on-which-board) says what that changes for
pinfer.

## Before you start

- A Zero 2 W running Raspberry Pi OS 13 (trixie), reached over ssh.
- `gpu_mem=16` already in `/boot/firmware/config.txt` (the README says why).
- No camera, Bluetooth device or speaker that you want to use.

## Apply

```sh
C=/boot/firmware/config.txt
[ -f $C.pre-trim ] || sudo cp -p $C $C.pre-trim
# audio off, then Bluetooth
sudo sed -i 's/^dtparam=audio=on$/dtparam=audio=off/' $C
grep -qx 'dtoverlay=disable-bt' $C || sudo sed -i '/^gpu_mem=16$/a dtoverlay=disable-bt' $C

sudo tee /etc/modprobe.d/pinfer-headless.conf >/dev/null <<'EOT'
# At gpu_mem=16 the cut-down firmware has no camera or codec services, so
# these drivers load and find nothing to talk to.
blacklist bcm2835_codec
blacklist bcm2835_isp
blacklist bcm2835_v4l2
blacklist bcm2835_mmal_vchiq
blacklist vc_sm_cma
# audio=off still loads this one, with both of its outputs disabled.
blacklist snd_bcm2835
EOT

# The journal lives in RAM here; hold it to 4 MB.
sudo mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nRuntimeMaxUse=4M\n' | sudo tee /etc/systemd/journald.conf.d/pinfer-headless.conf >/dev/null

sudo systemctl disable bluetooth.service getty@tty1.service apt-daily.timer apt-daily-upgrade.timer man-db.timer
sudo systemctl --global mask mpris-proxy.service   # each user's Bluetooth media proxy
sudo touch /etc/cloud/cloud-init.disabled
sudo reboot
```

After the reboot `lsmod` lists 34 modules, against 60 before.

The display driver (`dtoverlay=vc4-kms-v3d`) stays on. Turned off as well,
it freed another 2–3 MB: about 343,000 kB available against 340,600, three
readings each. But the LFM2.5-230M then decoded 11.6 and 14.5 tok/s after a
fresh boot, against 11.9 and 15.0 with it (two boots each, README's
protocol). It was back to 11.8 and 14.9 only after 45 minutes of other runs.

## Undo

```sh
sudo cp /boot/firmware/config.txt.pre-trim /boot/firmware/config.txt
sudo rm /etc/modprobe.d/pinfer-headless.conf /etc/systemd/journald.conf.d/pinfer-headless.conf /etc/cloud/cloud-init.disabled
sudo systemctl enable bluetooth.service getty@tty1.service apt-daily.timer apt-daily-upgrade.timer man-db.timer
sudo systemctl --global unmask mpris-proxy.service
sudo reboot
```

`config.txt.pre-trim` is the file as it stood before the trim, so copying it
back also drops any edit made to `config.txt` since.

## What you give up

- A screen still shows the console, but with no login prompt on it.
- Bluetooth and audio.
- The daily package-list check, so update by hand:
  `sudo apt update && sudo apt full-upgrade`. On the measured board those
  timers fetched nothing anyway, since `APT::Periodic` was unset.
- cloud-init stops re-applying Raspberry Pi Imager's first-boot settings,
  so editing `user-data` or `network-config` on the boot partition no
  longer changes anything. The Wi-Fi profile survives in
  `/etc/netplan/90-NM-*.yaml`.
- serial0, the UART on GPIO 14 and 15, becomes `ttyAMA0` instead of
  `ttyS0`.

## What it measured

On a Zero 2 W under Raspberry Pi OS 13 (kernel 6.18.50+rpt-rpi-v8,
`gpu_mem=16`), each figure was read over one ssh login after a fresh boot,
untrimmed on 2026-10-25 and 26 and trimmed on 2026-10-26:

| | untrimmed | trimmed, three boots |
|---|---|---|
| MemAvailable at ssh-up | 329,560 and 332,084 kB | 338,180–341,932 kB |
| MemAvailable a few minutes later | 334,432 kB | 335,896–344,104 kB |
| boot, kernel + userspace | 39.8 s | 30.7–31.0 s |
| reboot to ssh | 49 s | 44–46 s |
| modules | 60 | 34 |

Readings of one setup move by up to about 5 MB from boot to boot. The mean
of the trimmed boots is about 9,300 kB above the untrimmed mean at ssh-up,
and 6,300 kB a few minutes later. The ssh login holds about 10.6 MB of
private memory of its own: sshd-session, the user's systemd manager, sd-pam,
bash and the user's D-Bus. Started as a service with no one logged in,
`pinfer serve` gets that back too.
