//! `cargo xtask e2e`, ssh phase: the host's OpenSSH client against the guest's `sshd`.
//! Two headless boots (no display: `--gpu none`) on a scratch disk with a throw-away key
//! authorized from the host, the guest's port 22 forwarded from 127.0.0.1 only:
//!
//! 1. `exec`: output and exit status (`echo`, a pipeline, a failing command, `exit 7`),
//!    messages on ssh's stderr (extended data) apart from the output, a
//!    1 MiB upload through stdin and the same bytes downloaded back (windows both ways),
//!    an interactive pty session (`ssh -tt`) typing a command, Ctrl-C ending a running
//!    `grep` by the Ctrl-C rule (status 130 at the prompt), a stranger's key refused,
//!    password authentication not offered, two connections at once; the serial log names
//!    the key's fingerprint and never the host key.
//! 2. Reboot on the same disk: the host key is the same (`StrictHostKeyChecking=yes`
//!    against the known_hosts the first boot wrote) and matches the `.pub` file on disk.
//! 3. Settings → Remote Login (desktop boot, no `sshd=`, a fresh disk, guest ports 22 and
//!    2222 forwarded): the throw-away public key pasted into the page, Remote Login switched
//!    on: the client logs in with it; a program in the ssh session has no service-control
//!    capability; the page's fingerprint matches `ssh-keygen -lf`. Remove confirmed while
//!    a shell rewrote the file (the line moved): nothing removed; Remove again: refused;
//!    added again. With a session open, switching off asks first (cancelled) and a port
//!    change asks too (confirmed): the "To connect" line follows, the old port refuses, the
//!    new one accepts. An edit made from a shell to `sshd.conf` survives the page's
//!    rewrites. Switched off: refused. `sshd.conf` and `authorized_keys` read back from the
//!    host.
//!
//! Hermetic and private: keys and known_hosts under `target/e2e/ssh/`; every `ssh` runs
//! with `-F /dev/null`, `IdentitiesOnly`, no agent, `BatchMode`, a connect timeout; nothing
//! in `~/.ssh` is read or written. Skipped when the host has no `ssh` client.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::e2e::Report;
use crate::qemu::Gpu;
use crate::screenshot::{Session, SessionOpts};

const READY: &str = "sshd: listening on port 22";

fn ssh_available() -> bool {
    Command::new("ssh")
        .arg("-V")
        .stderr(Stdio::null())
        .status()
        .is_ok()
        && Command::new("ssh-keygen")
            .arg("-?")
            .stderr(Stdio::null())
            .status()
            .is_ok()
}

fn keygen(path: &Path) -> Result<(), String> {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(path.with_extension("pub"));
    let st = Command::new("ssh-keygen")
        .args(["-q", "-t", "ed25519", "-N", "", "-C", "vibeos-e2e", "-f"])
        .arg(path)
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("ssh-keygen: {e}"))?;
    if !st.success() {
        return Err("ssh-keygen failed".into());
    }
    Ok(())
}

/// A free TCP port on the host's loopback (bound and released).
fn free_port() -> Result<u16, String> {
    let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    Ok(l.local_addr().map_err(|e| e.to_string())?.port())
}

struct Out {
    status: i32,
    stdout: Vec<u8>,
    stderr: String,
}

impl Out {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }
}

/// Input for `ssh`, step by step: typing waits for the guest's answer to what was typed
/// before (no timing assumptions).
enum Step {
    Send(Vec<u8>),
    /// Wait until the output (after the previous `Expect`'s match) contains this.
    Expect(&'static str),
    /// Wait until the test says so.
    Gate(std::sync::mpsc::Receiver<()>),
}

type Script = Vec<Step>;

/// The output read so far, shared with the input thread.
type Shared = std::sync::Arc<(std::sync::Mutex<Vec<u8>>, std::sync::Condvar)>;

/// Waits until `out[*from..]` contains `pat` (60 s at most); moves `from` past it.
fn expect(out: &Shared, from: &mut usize, pat: &str) -> bool {
    let end = Instant::now() + Duration::from_secs(60);
    let (m, cv) = &**out;
    let mut g = m.lock().unwrap();
    loop {
        if let Some(i) = g[*from..]
            .windows(pat.len())
            .position(|w| w == pat.as_bytes())
        {
            *from += i + pat.len();
            return true;
        }
        let now = Instant::now();
        if now >= end {
            return false;
        }
        g = cv.wait_timeout(g, end - now).unwrap().0;
    }
}

struct Host {
    dir: PathBuf,
    port: u16,
    /// `StrictHostKeyChecking` value.
    strict: &'static str,
}

impl Host {
    fn ssh(
        &self,
        key: &str,
        extra: &[&str],
        cmd: Option<&str>,
        input: Option<Script>,
    ) -> Result<Out, String> {
        let d = &self.dir;
        let mut c = Command::new("ssh");
        c.args(["-F", "/dev/null"])
            .args(["-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none"])
            .arg("-o")
            .arg(format!(
                "UserKnownHostsFile={}",
                d.join("known_hosts").display()
            ))
            .args([
                "-o",
                "GlobalKnownHostsFile=/dev/null",
                "-o",
                "BatchMode=yes",
            ])
            .arg("-o")
            .arg(format!("StrictHostKeyChecking={}", self.strict))
            .args(["-o", "ConnectTimeout=20", "-o", "ConnectionAttempts=1"])
            .args([
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-o",
                "UpdateHostKeys=no",
            ])
            .args([
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "KbdInteractiveAuthentication=no",
            ])
            .args(["-o", "LogLevel=ERROR"])
            // Headless CI runners often leave TERM unset, which makes OpenSSH send an empty
            // terminal name in pty-req (rejected by sshd's valid_term check).
            .env("TERM", "xterm-256color")
            .arg("-i")
            .arg(d.join(key))
            .args(["-p", &self.port.to_string()])
            .args(extra)
            .arg("vibe@127.0.0.1");
        if let Some(cmd) = cmd {
            c.arg(cmd);
        }
        c.stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        let mut child = c.spawn().map_err(|e| format!("ssh: {e}"))?;
        let shared: Shared = Default::default();
        if let Some(script) = input {
            let mut w = child.stdin.take().unwrap();
            let out = shared.clone();
            std::thread::spawn(move || {
                let mut from = 0;
                for step in script {
                    let ok = match step {
                        Step::Send(bytes) => w.write_all(&bytes).and_then(|_| w.flush()).is_ok(),
                        Step::Expect(p) => expect(&out, &mut from, p),
                        Step::Gate(rx) => rx.recv_timeout(Duration::from_secs(60)).is_ok(),
                    };
                    if !ok {
                        return; // the checks on the output report what is missing
                    }
                }
            });
        }
        let mut so = child.stdout.take().unwrap();
        let mut se = child.stderr.take().unwrap();
        let out = shared.clone();
        let t_out = std::thread::spawn(move || {
            let mut b = [0u8; 4096];
            while let Ok(n) = so.read(&mut b) {
                if n == 0 {
                    break;
                }
                out.0.lock().unwrap().extend_from_slice(&b[..n]);
                out.1.notify_all();
            }
            core::mem::take(&mut *out.0.lock().unwrap())
        });
        let t_err = std::thread::spawn(move || {
            let mut v = String::new();
            let _ = se.read_to_string(&mut v);
            v
        });
        let deadline = Instant::now() + Duration::from_secs(90);
        let status = loop {
            if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
                break st.code().unwrap_or(-1);
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("ssh {cmd:?} did not finish in 90 s"));
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        Ok(Out {
            status,
            stdout: t_out.join().unwrap_or_default(),
            stderr: t_err.join().unwrap_or_default(),
        })
    }
}

fn boot(rest: &[String], quiet: bool, disk: &Path, port: u16) -> Result<Session, String> {
    let mut common = crate::parse(rest)?;
    common.disk = Some(disk.display().to_string());
    common.gpu = Gpu::None;
    common.hostfwd.push(format!("tcp:127.0.0.1:{port}-:22"));
    common.timeout.get_or_insert(300);
    let mut append = String::from("sshd=22");
    if !common.append.is_empty() {
        append.push(' ');
        append.push_str(&std::mem::take(&mut common.append));
    }
    Session::start(&SessionOpts {
        common,
        ready: READY.into(),
        quiet,
        append,
    })
}

/// Runs the phase; returns its report and the count of kernel warning/error log lines.
pub fn run(rest: &[String], quiet: bool, out: &Path) -> Result<(Report, usize), String> {
    let mut r = Report::default();
    if !ssh_available() {
        eprintln!("xtask: e2e ssh: skipped (no ssh client on this host)");
        return Ok((r, 0));
    }
    let dir = out.join("ssh");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    keygen(&dir.join("id"))?;
    keygen(&dir.join("stranger"))?;
    let disk = out.join("ssh-disk.img");
    let mut fs = vibe_fs::host::create_image(&disk, 64 << 20)?;
    fs.sync().map_err(|e| e.to_string())?;
    drop(fs);
    crate::ssh::authorize_key(&disk, &dir.join("id.pub"))?;
    let user_key = crate::ssh::read_pub(&dir.join("id.pub"))?[0];
    let mut bad = 0;

    // ---- first boot ------------------------------------------------------------------
    let port = free_port()?;
    let mut s = boot(rest, quiet, &disk, port)?;
    let h = Host {
        dir: dir.clone(),
        port,
        strict: "accept-new",
    };
    let res = first_boot(&h, &mut s, &mut r, &user_key);
    let log = s.serial_lines();
    let _ = std::fs::write(out.join("serial-ssh-1.log"), log.join("\n") + "\n");
    s.quit();
    bad += crate::e2e::bad_log_lines(&log);
    res?;
    // The host key never reaches the log (no form of its private half).
    let mut fs = vibe_fs::host::open_image(&disk, true)?;
    let key_file = crate::ssh::read_file_bytes(&mut fs, "/etc/ssh/host_ed25519_key")?;
    let host_pub = crate::ssh::read_file(&mut fs, "/etc/ssh/host_ed25519_key.pub")?;
    drop(fs);
    r.check(key_file.as_ref().is_some_and(|k| k.len() == 72), || {
        "host key file missing or not 72 bytes".into()
    });
    if let Some(k) = &key_file {
        let seed = &k[8..40];
        let hex: String = seed.iter().map(|b| format!("{b:02x}")).collect();
        let all = log.join("\n");
        r.check(!all.contains(&hex) && !all.contains(&hex[..16]), || {
            "the host key's private half appears in the serial log".into()
        });
    }

    // ---- second boot: same host key ---------------------------------------------------
    let port = free_port()?;
    let s = boot(rest, quiet, &disk, port)?;
    let h = Host {
        dir: dir.clone(),
        port,
        strict: "yes",
    };
    // known_hosts names the host by port: copy the first boot's line to the new port.
    let kh = std::fs::read_to_string(dir.join("known_hosts")).map_err(|e| e.to_string())?;
    let key = kh
        .lines()
        .next()
        .and_then(|l| l.split_once(' '))
        .map(|x| x.1.to_string());
    r.check(key.is_some(), || {
        "no known_hosts entry after the first boot".into()
    });
    let key = key.unwrap_or_default();
    std::fs::write(
        dir.join("known_hosts"),
        format!("[127.0.0.1]:{port} {key}\n"),
    )
    .map_err(|e| e.to_string())?;
    let res = (|| -> Result<(), String> {
        let o = h.ssh("id", &[], Some("echo same key"), None)?;
        r.check(o.status == 0 && o.text() == "same key\n", || {
            format!(
                "after reboot: status {} {:?} {}",
                o.status,
                o.text(),
                o.stderr
            )
        });
        Ok(())
    })();
    let log = s.serial_lines();
    let _ = std::fs::write(out.join("serial-ssh-2.log"), log.join("\n") + "\n");
    s.quit();
    bad += crate::e2e::bad_log_lines(&log);
    res?;
    r.check(
        host_pub.as_deref().is_some_and(|p| {
            let mut w = p.split_whitespace();
            let mut k = key.split_whitespace();
            w.next() == k.next() && w.next() == k.next()
        }),
        || format!("host key .pub on disk {host_pub:?} differs from what ssh saw ({key})"),
    );
    r.check(
        !log.iter().any(|l| l.contains("generated a new host key")),
        || "the second boot generated a new host key".into(),
    );

    // ---- third boot: managed from Settings → Remote Login --------------------------------
    bad += remote_login_ui(rest, quiet, out, &dir, &mut r)?;
    Ok((r, bad))
}

/// `ssh-keygen -lf FILE`'s fingerprint.
fn keygen_fingerprint(pubfile: &Path) -> Result<String, String> {
    let o = Command::new("ssh-keygen")
        .arg("-lf")
        .arg(pubfile)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("ssh-keygen -lf: {e}"))?;
    String::from_utf8_lossy(&o.stdout)
        .split_whitespace()
        .nth(1)
        .map(String::from)
        .ok_or_else(|| "ssh-keygen -lf: no fingerprint".into())
}

/// Runs `cmd` over ssh and checks it prints `want` (status 0).
fn ssh_says(h: &Host, r: &mut Report, cmd: &str, want: &str, what: &str) -> Result<(), String> {
    let o = h.ssh("id", &[], Some(cmd), None)?;
    r.check(o.status == 0 && o.text().contains(want), || {
        format!("{what}: status {} {:?} {}", o.status, o.text(), o.stderr)
    });
    Ok(())
}

/// Checks a login is refused (ssh exits 255, nothing ran).
fn refused(h: &Host, r: &mut Report, what: &str) -> Result<(), String> {
    let o = h.ssh("id", &[], Some("echo should not run"), None)?;
    r.check(o.status == 255 && o.text().is_empty(), || {
        format!("{what}: status {} {:?} {}", o.status, o.text(), o.stderr)
    });
    Ok(())
}

/// Boot 3 (see the module docs); returns the count of kernel warning/error lines.
fn remote_login_ui(
    rest: &[String],
    quiet: bool,
    out: &Path,
    dir: &Path,
    r: &mut Report,
) -> Result<usize, String> {
    use crate::e2e_remote::{at, click, open, pos, scroll, sleep};
    let disk = out.join("ssh-ui.img");
    let _ = std::fs::remove_file(&disk);
    let port = free_port()?;
    let port2 = free_port()?;
    let mut s = crate::e2e_remote::boot_fwd(
        rest,
        quiet,
        &disk,
        "",
        &[
            format!("tcp:127.0.0.1:{port}-:22"),
            format!("tcp:127.0.0.1:{port2}-:2222"),
        ],
    )?;
    let pub_line = std::fs::read_to_string(dir.join("id.pub")).map_err(|e| e.to_string())?;
    let pub_line = pub_line.trim().to_string();
    let fp = keygen_fingerprint(&dir.join("id.pub"))?;
    let _ = std::fs::remove_file(dir.join("known_hosts"));
    let h = Host {
        dir: dir.to_path_buf(),
        port,
        strict: "accept-new",
    };
    let h2 = Host {
        dir: dir.to_path_buf(),
        port: port2,
        strict: "no",
    };
    let res = (|| -> Result<(), String> {
        let c = open(&mut s, 100)?;
        s.wait_serial("settings: remote login off | off", Duration::from_secs(10))?;
        // Paste the key: typed into the field, Enter adds it.
        let paste = |s: &mut Session, p: (i32, i32)| -> Result<(), String> {
            let (x, y) = pos(c, p, 100);
            click(s, x, y)?;
            sleep(150);
            s.type_text(&pub_line)?;
            sleep(100);
            s.chord(&["ret"])
        };
        paste(&mut s, at::ADD_FIELD)?;
        let added = s.wait_serial("settings: remote key added", Duration::from_secs(10));
        r.check(added.as_ref().is_ok_and(|l| l.contains(&fp)), || {
            format!("remote login: key not added with fingerprint {fp}: {added:?}")
        });
        crate::e2e::shot(&mut s, "ssh-ui-1-key", out)?;
        // Switch on.
        let (x, y) = pos(c, at::SWITCH, 100);
        click(&mut s, x, y)?;
        s.wait_serial(
            "settings: remote login on requested",
            Duration::from_secs(10),
        )?;
        let line = s.wait_serial(
            "settings: remote login on: listening on port 22",
            Duration::from_secs(30),
        )?;
        r.check(line.contains("ssh vibe@10.0.2.15"), || {
            format!("remote login: how-to-connect line {line:?}")
        });
        sleep(500);
        crate::e2e::shot(&mut s, "ssh-ui-2-on", out)?;
        ssh_says(
            &h,
            r,
            "echo managed from Settings",
            "managed from Settings",
            "login after switching on",
        )?;
        // A program started in an ssh session has no service-control capability.
        ssh_says(
            &h,
            r,
            "/bin/tests child:fakesshd nocap",
            "nocap: none",
            "capability in an ssh session",
        )?;
        // The page's host key fingerprint is the one ssh saw, shown as the live one.
        let kh = std::fs::read_to_string(dir.join("known_hosts")).unwrap_or_default();
        let khf = dir.join("known_hosts.pub");
        let host_line = kh
            .lines()
            .next()
            .and_then(|l| l.split_once(' '))
            .map(|x| x.1.to_string())
            .unwrap_or_default();
        std::fs::write(&khf, format!("{host_line}\n")).map_err(|e| e.to_string())?;
        let host_fp = keygen_fingerprint(&khf).unwrap_or_default();
        let shown = s.serial_lines().iter().any(|l| {
            l.contains("settings: remote host key")
                && l.contains(&host_fp)
                && !l.contains("last start")
        });
        r.check(!host_fp.is_empty() && shown, || {
            format!("remote login: the page did not show the host key fingerprint {host_fp}")
        });
        // A .pub forged while the server runs: the page keeps showing the served key (it
        // comes from the server's report), also after re-reading its files.
        let forged = vibe_ssh::HostKey::from_seed(&[0x77; 32]);
        let forged_fp = vibe_ssh::keys::fingerprint(forged.public());
        ssh_says(
            &h,
            r,
            &format!(
                "echo \"{}\" > /data/etc/ssh/host_ed25519_key.pub; echo ok",
                vibe_ssh::keys::openssh_line(forged.public(), "forged")
            ),
            "ok",
            "forge the host key .pub from a shell",
        )?;
        let (x, y) = pos(c, (80, 71 + 38 * 2), 100);
        click(&mut s, x, y)?;
        sleep(400);
        let (x, y) = pos(c, at::SIDEBAR, 100);
        click(&mut s, x, y)?;
        sleep(600);
        r.check(
            !s.serial_lines().iter().any(|l| l.contains(&forged_fp)),
            || "remote login: the page showed a forged .pub as the server's key".into(),
        );
        // Remove, the file changing while the dialog is open (a comment inserted above the
        // key from a shell): nothing removed, the key still logs in.
        let (x, y) = pos(c, at::REMOVE_FIRST, 100);
        click(&mut s, x, y)?;
        sleep(400);
        crate::e2e::shot(&mut s, "ssh-ui-3-confirm", out)?;
        ssh_says(
            &h,
            r,
            &format!(
                "echo \"# inserted above\" > /data/etc/ssh/authorized_keys; echo \"{pub_line}\" >> /data/etc/ssh/authorized_keys; echo done"
            ),
            "done",
            "rewrite authorized_keys from a shell",
        )?;
        s.chord(&["ret"])?;
        let kept = s.wait_serial("settings: remote key not removed", Duration::from_secs(10));
        r.check(kept.is_ok(), || {
            "remote login: a removal confirmed for a line that moved went ahead".into()
        });
        ssh_says(
            &h,
            r,
            "echo still in",
            "still in",
            "login after a refused removal",
        )?;
        // Remove (confirmed with Enter: the default button) → refused.
        sleep(300);
        click(&mut s, x, y)?;
        sleep(400);
        s.chord(&["ret"])?;
        s.wait_serial("settings: remote key removed", Duration::from_secs(10))?;
        refused(&h, r, "login after Remove")?;
        // Added again.
        paste(&mut s, at::ADD_FIELD_ON_EMPTY)?;
        s.wait_serial("settings: remote key added", Duration::from_secs(10))?;
        ssh_says(&h, r, "echo again", "again", "login after adding again")?;
        // An edit made elsewhere is kept by the page's next rewrite of sshd.conf.
        ssh_says(
            &h,
            r,
            "echo \"# kept\" >> /data/etc/sshd.conf; echo ok",
            "ok",
            "edit sshd.conf from a shell",
        )?;
        // A session open: the page counts it; switching off asks first (Escape: kept on);
        // a port change asks too, and goes ahead (Enter).
        // The baseline first: the sessions above have ended, so the page must come back to
        // "None" and the log to "sessions 0" (a line the limiter held back arrives when its
        // window reopens). Taken too early, the baseline is the previous session's count.
        let mut ink_before = u32::MAX;
        let mut idle = false;
        for _ in 0..40 {
            let img = crate::e2e::shot(&mut s, "ssh-ui-2a-no-session", out)?;
            ink_before = sessions_ink(&img, c);
            if ink_before < SESSION_INK && last_sessions_line(&s).ends_with("sessions 0") {
                idle = true;
                break;
            }
            sleep(500);
        }
        r.check(idle, || {
            format!(
                "remote login: the count did not come back to none after the sessions ended \
                 (ink {ink_before}, log \"{}\")",
                last_sessions_line(&s)
            )
        });
        let logins = count(&s, "authenticated 'vibe'");
        let (tx, rx) = std::sync::mpsc::channel();
        let held = std::thread::scope(|sc| -> Result<bool, String> {
            let t = sc.spawn(|| {
                h.ssh(
                    "id",
                    &[],
                    Some("cat"),
                    Some(vec![
                        Step::Send(b"ping\n".to_vec()),
                        Step::Expect("ping"),
                        Step::Gate(rx),
                    ]),
                )
            });
            // The page itself: "None" becomes "1 remote session" (the snapshot path), then
            // the log converges to the current count within the limiter's window.
            wait_count(&s, "authenticated 'vibe'", logins + 1)?;
            let mut shown = false;
            for _ in 0..20 {
                let img = crate::e2e::shot(&mut s, "ssh-ui-2a-session", out)?;
                let ink = sessions_ink(&img, c);
                if ink > SESSION_INK && ink > 2 * ink_before {
                    shown = true;
                    break;
                }
                sleep(500);
            }
            // The last line was "sessions 0" (checked above), so this one is the new session's.
            let mut logged = false;
            for _ in 0..60 {
                if last_sessions_line(&s).ends_with("sessions 1") {
                    logged = true;
                    break;
                }
                sleep(250);
            }
            let counted = shown && logged;
            if !counted {
                eprintln!("e2e ssh: session count on screen {shown}, in the log {logged}");
            }
            let (x, y) = pos(c, at::SWITCH, 100);
            click(&mut s, x, y)?;
            sleep(500);
            crate::e2e::shot(&mut s, "ssh-ui-2b-confirm-off", out)?;
            s.chord(&["esc"])?;
            sleep(300);
            // The port field is below: scroll to it.
            scroll(&mut s, c, 6)?;
            sleep(300);
            crate::e2e::shot(&mut s, "ssh-ui-5-port", out)?;
            let (x, y) = pos(c, at::PORT_FIELD_SCROLLED, 100);
            click(&mut s, x, y)?;
            sleep(150);
            s.chord(&["ctrl", "a"])?;
            s.type_text("2222")?;
            s.chord(&["ret"])?;
            sleep(500);
            crate::e2e::shot(&mut s, "ssh-ui-5b-confirm-port", out)?;
            s.chord(&["ret"])?;
            let _ = tx.send(());
            let _ = t.join();
            Ok(counted)
        })?;
        r.check(held, || {
            "remote login: the open session was not counted".into()
        });
        r.check(
            !s.serial_lines()
                .iter()
                .any(|l| l.contains("settings: remote login off requested")),
            || "remote login: switched off without confirming with a session open".into(),
        );
        r.check(
            s.wait_serial(
                "settings: remote login port 2222 requested",
                Duration::from_secs(10),
            )
            .is_ok(),
            || "remote login: the port change was not requested".into(),
        );
        let line = s.wait_serial(
            "settings: remote login on: listening on port 2222",
            Duration::from_secs(30),
        );
        r.check(
            line.as_ref()
                .is_ok_and(|l| l.contains("ssh -p 2222 vibe@10.0.2.15")),
            || format!("remote login: after the port change: {line:?}"),
        );
        sleep(300);
        crate::e2e::shot(&mut s, "ssh-ui-6-port-2222", out)?;
        let o = h.ssh("id", &[], Some("echo old port"), None)?;
        r.check(o.status == 255 && o.text().is_empty(), || {
            format!(
                "old port after the change: status {} {}",
                o.status, o.stderr
            )
        });
        ssh_says(&h2, r, "echo new port", "new port", "login on the new port")?;
        // That start rewrote the forged .pub from the served key.
        r.check(
            s.find_serial("host_ed25519_key.pub missing or stale: rewritten")
                .is_some(),
            || "sshd did not rewrite the forged .pub at its next start".into(),
        );
        // Switched off (no session open: no question) → the port is closed.
        scroll(&mut s, c, -6)?;
        sleep(300);
        let (x, y) = pos(c, at::SWITCH, 100);
        click(&mut s, x, y)?;
        s.wait_serial(
            "settings: remote login off requested",
            Duration::from_secs(10),
        )?;
        s.wait_serial("settings: remote login off | off", Duration::from_secs(30))?;
        sleep(300);
        crate::e2e::shot(&mut s, "ssh-ui-4-off", out)?;
        refused(&h2, r, "login after switching off")?;
        Ok(())
    })();
    let log = s.serial_lines();
    let _ = std::fs::write(out.join("serial-ssh-3.log"), log.join("\n") + "\n");
    s.quit();
    res?;
    // The private key never reached the guest's log; the files read back as written.
    let private = std::fs::read_to_string(dir.join("id")).unwrap_or_default();
    let body: String = private
        .lines()
        .filter(|l| !l.starts_with("-----"))
        .collect();
    let all = log.join("\n");
    r.check(
        !all.contains(&body[..body.len().min(40)]) && !all.contains(&pub_line),
        || "key material in the serial log".into(),
    );
    let mut fs = vibe_fs::host::open_image(&disk, true)?;
    let conf = crate::ssh::read_file(&mut fs, "/etc/sshd.conf")?.unwrap_or_default();
    let keys = crate::ssh::read_file(&mut fs, "/etc/ssh/authorized_keys")?.unwrap_or_default();
    r.check(conf == "enabled = no\n# kept\nport = 2222\n", || {
        format!("sshd.conf after the UI: {conf:?}")
    });
    r.check(keys == format!("# inserted above\n{pub_line}\n"), || {
        format!("authorized_keys after the UI: {keys:?}")
    });
    Ok(crate::e2e::bad_log_lines(&log))
}

/// Text pixels in the "Open sessions" value: "None" stays under it, "1 remote session" is
/// well over (229 at 100 %).
const SESSION_INK: u32 = 150;

/// Text pixels of the "Open sessions" value (on, one key, page at the top, 100 %).
fn sessions_ink(img: &crate::e2e::Image, c: crate::e2e_remote::R) -> u32 {
    let r = crate::e2e_remote::R {
        x: c.x + 370,
        y: c.y + 208,
        w: 240,
        h: 22,
    };
    crate::e2e_remote::count(img, r, |r, g, b| crate::e2e_remote::luma(r, g, b) < 110)
}

/// The last session-count line Settings logged.
fn last_sessions_line(s: &Session) -> String {
    s.serial_lines()
        .iter()
        .rev()
        .find(|l| l.contains("settings: remote login sessions "))
        .map(|l| l.trim_end().to_string())
        .unwrap_or_default()
}

fn count(s: &Session, text: &str) -> usize {
    s.serial_lines().iter().filter(|l| l.contains(text)).count()
}

/// Waits (30 s at most) until `n` serial lines contain `text`.
fn wait_count(s: &Session, text: &str, n: usize) -> Result<(), String> {
    let end = Instant::now() + Duration::from_secs(30);
    while count(s, text) < n {
        if Instant::now() >= end {
            return Err(format!("timeout waiting for {n} lines with \"{text}\""));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

/// Reads from an idle socket until the server closes it (or `limit` passes); returns
/// whether it closed.
fn closes_within(c: &mut std::net::TcpStream, limit: Duration) -> bool {
    let end = Instant::now() + limit;
    let mut b = [0u8; 512];
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        let _ = c.set_read_timeout(Some(left));
        match c.read(&mut b) {
            Ok(0) => return true,
            Ok(_) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return false;
            }
            Err(_) => return true,
        }
    }
}

/// Silent connections (nothing sent) and banner-only ones (an identification line, then
/// nothing) do not keep the owner out: newcomers push out the least advanced (silent first,
/// then banner-only), the owner's is never pushed out once its keys are in place, and the
/// idle ones end at their deadlines (identification 5 s, key exchange 10 s).
fn idle_connections_do_not_lock_out(h: &Host, s: &Session, r: &mut Report) -> Result<(), String> {
    let _ = s;
    let mut idle = Vec::new();
    for i in 0..5 {
        let mut c =
            std::net::TcpStream::connect(("127.0.0.1", h.port)).map_err(|e| e.to_string())?;
        // One at a time (see the note on QEMU's user networking below): the server's
        // identification line says the guest accepted it.
        c.set_read_timeout(Some(Duration::from_secs(10)))
            .map_err(|e| e.to_string())?;
        let mut greeting = Vec::new();
        let mut b = [0u8; 1];
        while !greeting.ends_with(b"\r\n") {
            match c.read(&mut b) {
                Ok(1) => greeting.push(b[0]),
                _ => break,
            }
        }
        r.check(greeting.starts_with(b"SSH-2.0-"), || {
            format!(
                "idle connection: greeting {:?}",
                String::from_utf8_lossy(&greeting)
            )
        });
        if i % 2 == 1 {
            c.write_all(b"SSH-2.0-idle\r\n")
                .map_err(|e| e.to_string())?;
        }
        idle.push(c);
    }
    let t = Instant::now();
    let o = h.ssh("id", &[], Some("echo admitted"), None)?;
    r.check(o.status == 0 && o.text() == "admitted\n", || {
        format!(
            "login with 5 idle connections: status {} {:?} {}",
            o.status,
            o.text(),
            o.stderr
        )
    });
    r.check(t.elapsed() < Duration::from_secs(10), || {
        format!(
            "login with 5 idle connections took {} ms",
            t.elapsed().as_millis()
        )
    });
    // Three were pushed out at once (the silent ones: two by later idle ones, one by the
    // login); the banner-only ones end at the key exchange deadline (10 s from their start).
    let closed: Vec<bool> = idle
        .iter_mut()
        .map(|c| closes_within(c, Duration::from_millis(500)))
        .collect();
    let quick = closed.iter().filter(|&&c| c).count();
    r.check(quick >= 3, || {
        format!("{quick} idle connections pushed out, want 3")
    });
    let mut late = 0;
    for (c, done) in idle.iter_mut().zip(&closed) {
        if !done && !closes_within(c, Duration::from_secs(13)) {
            late += 1;
        }
    }
    r.check(late == 0, || {
        format!("{late} idle connections left open past their deadline")
    });
    Ok(())
}

fn first_boot(
    h: &Host,
    s: &mut Session,
    r: &mut Report,
    user_key: &[u8; 32],
) -> Result<(), String> {
    let t = Instant::now();
    // exec, output, exit status.
    let o = h.ssh("id", &[], Some("echo hello from vibeOS"), None)?;
    r.check(o.status == 0 && o.text() == "hello from vibeOS\n", || {
        format!(
            "echo: status {}, out {:?}, err {}",
            o.status,
            o.text(),
            o.stderr
        )
    });
    let o = h.ssh(
        "id",
        &[],
        Some("echo alpha beta gamma | grep beta | wc -w"),
        None,
    )?;
    r.check(o.status == 0 && o.text().trim() == "3", || {
        format!("pipeline: status {}, out {:?}", o.status, o.text())
    });
    let o = h.ssh("id", &[], Some("false"), None)?;
    r.check(o.status == 1, || format!("false: status {}", o.status));
    let o = h.ssh("id", &[], Some("exit 7"), None)?;
    r.check(o.status == 7, || format!("exit 7: status {}", o.status));
    let o = h.ssh("id", &[], Some("no-such-command"), None)?;
    r.check(
        o.status == 127 && o.text().is_empty() && o.stderr.contains("no-such-command"),
        || {
            format!(
                "unknown command: status {}, out {:?}, err {}",
                o.status,
                o.text(),
                o.stderr
            )
        },
    );
    // Without a pty, messages are ssh's stderr (extended data), apart from the output.
    let o = h.ssh(
        "id",
        &[],
        Some("echo out; echo e1 >&2; head /no/such; echo end"),
        None,
    )?;
    r.check(
        o.status == 0
            && o.text() == "out\nend\n"
            && o.stderr.starts_with("e1\nhead: ")
            && o.stderr.contains("/no/such"),
        || {
            format!(
                "error stream: status {}, out {:?}, err {:?}",
                o.status,
                o.text(),
                o.stderr
            )
        },
    );
    // The secret store: no handle reaches it and no path does (probe on every handle
    // number); the agent there has no access to it either.
    ssh_says(
        h,
        r,
        "/bin/tests child:secretprobe",
        "secretprobe: no access",
        "secret store from ssh",
    )?;
    let o = h.ssh("id", &[], Some("agent key status"), None)?;
    r.check(
        o.status == 1 && o.stderr.contains("no access to the key store"),
        || format!("agent key status over ssh: {} {:?}", o.status, o.stderr),
    );
    eprintln!("e2e ssh: exec checks done ({} ms)", t.elapsed().as_millis());

    // 1 MiB up through stdin, then back down.
    let big: Vec<u8> = (0..1u32 << 20)
        .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
        .collect();
    let o = h.ssh(
        "id",
        &[],
        Some("cat > /data/big; wc -c /data/big"),
        Some(vec![Step::Send(big.clone())]),
    )?;
    r.check(
        o.status == 0 && o.text().contains(&(1u32 << 20).to_string()),
        || {
            format!(
                "upload: status {}, out {:?}, err {}",
                o.status,
                o.text(),
                o.stderr
            )
        },
    );
    let o = h.ssh("id", &[], Some("cat /data/big"), None)?;
    r.check(o.status == 0 && o.stdout == big, || {
        format!(
            "download: status {}, {} of {} bytes",
            o.status,
            o.stdout.len(),
            big.len()
        )
    });
    eprintln!(
        "e2e ssh: 1 MiB up and down ({} ms)",
        t.elapsed().as_millis()
    );

    // An interactive session in a pty: a typed command, Ctrl-C on a running program.
    // Each key press waits for the shell's answer to the previous one: the prompt, the
    // command's output, the echo of the accepted `grep` line (after which the shell's next
    // read of its control channel is in its wait for grep: the Ctrl-C reaches grep), the
    // `^C` the shell prints when grep is gone.
    let script: Script = vec![
        Step::Expect("$ "),
        Step::Send(b"echo typed-in-pty\r".to_vec()),
        Step::Expect("\r\ntyped-in-pty\r\n"),
        Step::Send(b"grep zzz\r".to_vec()),
        Step::Expect("grep zzz\r\n"),
        Step::Send(vec![3]),
        Step::Expect("^C"),
        Step::Send(b"echo status-$?\r".to_vec()),
        Step::Expect("status-130"),
        Step::Send(b"exit\r".to_vec()),
    ];
    let o = h.ssh("id", &["-tt"], None, Some(script))?;
    let text = o.text();
    r.check(text.contains("typed-in-pty\r\n"), || {
        format!("pty: {text:?}")
    });
    r.check(text.contains("status-130"), || format!("Ctrl-C: {text:?}"));
    r.check(o.status == 0, || {
        format!("pty session: status {} {}", o.status, o.stderr)
    });
    eprintln!("e2e ssh: pty session ({} ms)", t.elapsed().as_millis());

    idle_connections_do_not_lock_out(h, s, r)?;
    eprintln!(
        "e2e ssh: login past idle connections ({} ms)",
        t.elapsed().as_millis()
    );

    // A stranger's key; passwords not offered.
    let o = h.ssh("stranger", &[], Some("echo no"), None)?;
    r.check(o.status == 255 && o.stdout.is_empty(), || {
        format!("stranger: status {}, out {:?}", o.status, o.text())
    });
    r.check(o.stderr.contains("Permission denied (publickey)"), || {
        format!("stranger: {}", o.stderr)
    });
    let o = h.ssh(
        "id",
        &[
            "-o",
            "PreferredAuthentications=password,keyboard-interactive",
        ],
        Some("echo no"),
        None,
    )?;
    r.check(
        o.status == 255 && o.stderr.contains("Permission denied (publickey)"),
        || format!("password: status {}, {}", o.status, o.stderr),
    );

    // Two connections at once: the first waits for its input until the second has finished.
    // (The second starts once the first is logged in, not at the same instant: QEMU's user
    // networking resets host connections that arrive at a forwarded port together, before
    // the guest sees them.)
    let data: Vec<u8> = vec![b'x'; 200_000];
    let (go, gate) = std::sync::mpsc::channel();
    let logins = count(s, "authenticated 'vibe'");
    let first = {
        let h = Host {
            dir: h.dir.clone(),
            port: h.port,
            strict: h.strict,
        };
        let d = data.clone();
        std::thread::spawn(move || {
            h.ssh(
                "id",
                &[],
                Some("wc -c"),
                Some(vec![Step::Gate(gate), Step::Send(d)]),
            )
        })
    };
    wait_count(s, "authenticated 'vibe'", logins + 1)?;
    let o = h.ssh(
        "id",
        &[],
        Some("wc -c"),
        Some(vec![Step::Send(data.clone())]),
    )?;
    let _ = go.send(());
    r.check(o.status == 0 && o.text().trim() == "200000", || {
        format!(
            "second connection: status {}, out {:?}, err {}",
            o.status,
            o.text(),
            o.stderr
        )
    });
    let o = first.join().map_err(|_| "thread")??;
    r.check(o.status == 0 && o.text().trim() == "200000", || {
        format!(
            "first connection: status {}, out {:?}, err {}",
            o.status,
            o.text(),
            o.stderr
        )
    });
    // Both were authenticated before either ended.
    let log = s.serial_lines();
    let auths: Vec<usize> = log
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains("authenticated 'vibe'"))
        .map(|(i, _)| i)
        .collect();
    let ends: Vec<usize> = log
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains("disconnected:"))
        .map(|(i, _)| i)
        .collect();
    r.check(
        auths.len() >= 2 && ends.len() >= 2 && auths[auths.len() - 1] < ends[ends.len() - 2],
        || "the two connections did not overlap".into(),
    );
    eprintln!(
        "e2e ssh: two connections at once ({} ms)",
        t.elapsed().as_millis()
    );

    // The log: the key's fingerprint on success, refusals, no secrets.
    let fp = vibe_ssh::keys::fingerprint(user_key);
    s.wait_serial(&format!("with key {fp}"), Duration::from_secs(5))?;
    r.check(s.find_serial("refused key").is_some(), || {
        "no refusal logged".into()
    });
    Ok(())
}
