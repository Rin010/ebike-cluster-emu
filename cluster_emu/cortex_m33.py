"""ARM Cortex-M33 exception, NVIC, SysTick, PendSV, and EXC_RETURN engine for Unicorn."""
from __future__ import annotations

import struct
from typing import Callable, Optional
from unicorn import Uc, UC_HOOK_INTR, UC_HOOK_MEM_FETCH_UNMAPPED, UC_HOOK_MEM_WRITE, UC_HOOK_MEM_READ
from unicorn.arm_const import (
    UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3,
    UC_ARM_REG_R12, UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_SP,
    UC_ARM_REG_XPSR, UC_ARM_REG_MSP, UC_ARM_REG_PSP, UC_ARM_REG_CONTROL,
    UC_ARM_REG_PRIMASK, UC_ARM_REG_BASEPRI, UC_ARM_REG_FPSCR,
    UC_ARM_REG_S0, UC_ARM_REG_S1, UC_ARM_REG_S2, UC_ARM_REG_S3,
    UC_ARM_REG_S4, UC_ARM_REG_S5, UC_ARM_REG_S6, UC_ARM_REG_S7,
    UC_ARM_REG_S8, UC_ARM_REG_S9, UC_ARM_REG_S10, UC_ARM_REG_S11,
    UC_ARM_REG_S12, UC_ARM_REG_S13, UC_ARM_REG_S14, UC_ARM_REG_S15,
)

S_REGS = [
    UC_ARM_REG_S0, UC_ARM_REG_S1, UC_ARM_REG_S2, UC_ARM_REG_S3,
    UC_ARM_REG_S4, UC_ARM_REG_S5, UC_ARM_REG_S6, UC_ARM_REG_S7,
    UC_ARM_REG_S8, UC_ARM_REG_S9, UC_ARM_REG_S10, UC_ARM_REG_S11,
    UC_ARM_REG_S12, UC_ARM_REG_S13, UC_ARM_REG_S14, UC_ARM_REG_S15,
]

# SCS / SCB / SysTick / NVIC register addresses
SYST_CSR   = 0xE000E010
SYST_RVR   = 0xE000E014
SYST_CVR   = 0xE000E018
SCB_ICSR   = 0xE000ED04
SCB_VTOR   = 0xE000ED08
SCB_AIRCR  = 0xE000ED0C
SCB_CPACR  = 0xE000ED88
NVIC_ISER0 = 0xE000E100
NVIC_ICER0 = 0xE000E180
NVIC_ISPR0 = 0xE000E200
NVIC_ICPR0 = 0xE000E280

VEC_SVC     = 11
VEC_PENDSV  = 14
VEC_SYSTICK = 15


class CortexM33Core:
    """Implements ARMv8-M / Cortex-M33 exception stacking, unstacking, SysTick, and PendSV."""

    def __init__(self, uc: Uc, vtor_default: int = 0x00010400):
        self.uc = uc
        self.vtor = vtor_default
        self.in_handler = False
        self.active_vec = 0
        self.pending_pendsv = False
        self.pending_systick = False
        self.pending_irqs: list[int] = []
        self.nvic_enabled = [0] * 8  # up to 256 IRQs

        # SysTick state
        self.syst_csr = 0
        self.syst_rvr = 0x0001D4BF
        self.syst_cvr = 0
        self.tick_count = 0

        # Tracking stats
        self.svc_count = 0
        self.pendsv_count = 0
        self.systick_count = 0
        self.irq_count = 0
        self.reset_requested = False
        self.on_reset: Optional[Callable[[], None]] = None

        # Next PC to resume at after an exception entry/return stops emu_start
        self.next_pc: Optional[int] = None

        self._install_hooks()

    def _install_hooks(self) -> None:
        self.uc.hook_add(UC_HOOK_INTR, self._hook_intr)
        self.uc.hook_add(UC_HOOK_MEM_FETCH_UNMAPPED, self._hook_fetch_unmapped)
        self.uc.hook_add(UC_HOOK_MEM_WRITE, self._hook_scs_write, begin=0xE000E000, end=0xE000EFFF)
        self.uc.hook_add(UC_HOOK_MEM_READ, self._hook_scs_read, begin=0xE000E000, end=0xE000EFFF)

    def _read_vec(self, vec_num: int) -> int:
        raw = self.uc.mem_read(self.vtor + vec_num * 4, 4)
        return struct.unpack("<I", raw)[0]

    def _hook_scs_write(self, uc: Uc, access: int, address: int, size: int, value: int, user_data) -> None:
        if address == SCB_VTOR:
            self.vtor = value & 0xFFFFFF80
        elif address == SCB_ICSR:
            if value & (1 << 28):  # PENDSVSET
                self.pending_pendsv = True
                # Pre-write hook fires before PC advances; step past the STR instruction!
                pc = uc.reg_read(UC_ARM_REG_PC)
                hw = struct.unpack("<H", uc.mem_read(pc, 2))[0]
                ins_len = 4 if (hw >> 11) in (0x1D, 0x1E, 0x1F) else 2
                if self.can_take_interrupt(0xF0):
                    self.enter_exception(VEC_PENDSV, return_pc=pc + ins_len)
                    self.pending_pendsv = False
                    self.pendsv_count += 1
                    uc.emu_stop()
                elif not self.in_handler:
                    # Masked by BASEPRI in Thread mode; stop current chunk so outer loop
                    # single-steps the ~4 instructions until taskEXIT_CRITICAL() lowers BASEPRI.
                    self.next_pc = (pc + ins_len) | 1
                    uc.emu_stop()
            if value & (1 << 27):  # PENDSVCLR
                self.pending_pendsv = False
            if value & (1 << 26):  # PENDSTSET
                self.pending_systick = True
            if value & (1 << 25):  # PENDSTCLR
                self.pending_systick = False
        elif address == SCB_AIRCR:
            if (value & 0xFFFF0000) == 0x05FA0000 and (value & 0x4):  # SYSRESETREQ
                self.reset_requested = True
                if self.on_reset:
                    self.on_reset()
                uc.emu_stop()
        elif address == SYST_CSR:
            self.syst_csr = value & 0x00010007
        elif address == SYST_RVR:
            self.syst_rvr = value & 0x00FFFFFF
            self.syst_cvr = self.syst_rvr
        elif address == SYST_CVR:
            self.syst_cvr = 0
            self.syst_csr &= ~(1 << 16)
        elif NVIC_ISER0 <= address < NVIC_ISER0 + 32:
            idx = (address - NVIC_ISER0) // 4
            self.nvic_enabled[idx] |= value
        elif NVIC_ICER0 <= address < NVIC_ICER0 + 32:
            idx = (address - NVIC_ICER0) // 4
            self.nvic_enabled[idx] &= ~value

    def _hook_scs_read(self, uc: Uc, access: int, address: int, size: int, value: int, user_data) -> None:
        if address == SYST_CVR:
            # Decrement counter slightly on each read so busy-delay loops progress
            if self.syst_rvr > 0:
                step = max(1, self.syst_rvr // 8)
                if self.syst_cvr <= step:
                    self.syst_cvr = self.syst_rvr
                    self.syst_csr |= (1 << 16)
                else:
                    self.syst_cvr -= step
            uc.mem_write(SYST_CVR, struct.pack("<I", self.syst_cvr))
        elif address == SYST_CSR:
            uc.mem_write(SYST_CSR, struct.pack("<I", self.syst_csr))
            self.syst_csr &= ~(1 << 16)
        elif address == SCB_ICSR:
            val = (self.active_vec & 0x1FF)
            if self.pending_pendsv:
                val |= (1 << 28)
            if self.pending_systick:
                val |= (1 << 26)
            uc.mem_write(SCB_ICSR, struct.pack("<I", val))

    def _hook_intr(self, uc: Uc, intno: int, user_data) -> None:
        if intno == 2:  # SVC
            self.svc_count += 1
            pc = uc.reg_read(UC_ARM_REG_PC)
            # In Unicorn ARM Thumb, PC on SVC interrupt is already the next instruction
            self.enter_exception(VEC_SVC, return_pc=pc)
            uc.emu_stop()
        elif intno == 8:  # EXCP_EXCEPTION_EXIT (BX/POP to 0xFFFFFFxx)
            pc = uc.reg_read(UC_ARM_REG_PC)
            self.exit_exception(pc | 1)
            uc.emu_stop()
        else:
            # Unexpected CPU exception (e.g., UsageFault / HardFault)
            pc = uc.reg_read(UC_ARM_REG_PC)
            raise RuntimeError(f"Unhandled ARM CPU interrupt intno={intno} at PC={pc:#010x}")

    def _hook_fetch_unmapped(self, uc: Uc, access: int, address: int, size: int, value: int, user_data) -> bool:
        # Cortex-M EXC_RETURN magic range: 0xFF000000 .. 0xFFFFFFFF (standard 0xFFFFFFxx)
        if (address & 0xFF000000) == 0xFF000000:
            self.exit_exception(address)
            uc.emu_stop()
            return True
        return False

    def enter_exception(self, vec_num: int, return_pc: Optional[int] = None) -> None:
        uc = self.uc
        if return_pc is None:
            return_pc = uc.reg_read(UC_ARM_REG_PC)

        control = uc.reg_read(UC_ARM_REG_CONTROL)
        use_psp = (not self.in_handler) and bool(control & 0x2)
        fpca = bool(control & 0x4)

        sp = uc.reg_read(UC_ARM_REG_PSP if use_psp else UC_ARM_REG_MSP)
        r0 = uc.reg_read(UC_ARM_REG_R0)
        r1 = uc.reg_read(UC_ARM_REG_R1)
        r2 = uc.reg_read(UC_ARM_REG_R2)
        r3 = uc.reg_read(UC_ARM_REG_R3)
        r12 = uc.reg_read(UC_ARM_REG_R12)
        lr = uc.reg_read(UC_ARM_REG_LR)
        xpsr = uc.reg_read(UC_ARM_REG_XPSR) | 0x01000000  # ensure Thumb bit

        # Check 8-byte alignment
        frame_size = 0x68 if fpca else 0x20
        align_pad = 4 if ((sp - frame_size) & 4) else 0
        if align_pad:
            xpsr |= (1 << 9)
        else:
            xpsr &= ~(1 << 9)

        new_sp = sp - frame_size - align_pad
        if fpca:
            svals = [uc.reg_read(sr) for sr in S_REGS]
            fpscr = uc.reg_read(UC_ARM_REG_FPSCR)
            frame = struct.pack(
                "<8I16II4x",
                r0, r1, r2, r3, r12, lr, return_pc & ~1, xpsr,
                *svals, fpscr,
            )
        else:
            frame = struct.pack("<8I", r0, r1, r2, r3, r12, lr, return_pc & ~1, xpsr)

        uc.mem_write(new_sp, frame)

        if use_psp:
            uc.reg_write(UC_ARM_REG_PSP, new_sp)
        else:
            uc.reg_write(UC_ARM_REG_MSP, new_sp)

        # Compute EXC_RETURN
        # Bit 4: 0 = extended FP frame, 1 = basic frame
        # Bit 3: 1 = return to Thread, 0 = return to Handler
        # Bit 2: 1 = use PSP, 0 = use MSP
        exc_ret = 0xFFFFFFE1
        if not fpca:
            exc_ret |= 0x10
        if not self.in_handler:
            exc_ret |= 0x08
        if use_psp:
            exc_ret |= 0x04

        # Switch to Handler mode (MSP, FPCA=0)
        # IMPORTANT: Update CONTROL before writing SP so Unicorn aliases SP -> MSP!
        self.in_handler = True
        self.active_vec = vec_num
        uc.reg_write(UC_ARM_REG_CONTROL, control & ~0x6)
        msp = uc.reg_read(UC_ARM_REG_MSP)
        uc.reg_write(UC_ARM_REG_SP, msp)
        uc.reg_write(UC_ARM_REG_LR, exc_ret)
        # Update IPSR in xPSR (ensure Thumb bit 24 is set)
        uc.reg_write(UC_ARM_REG_XPSR, (xpsr & ~0x1FF) | 0x01000000 | (vec_num & 0x1FF))

        handler = self._read_vec(vec_num)
        self.next_pc = handler | 1

    def exit_exception(self, exc_return: int) -> None:
        uc = self.uc
        to_thread = bool(exc_return & 0x08)
        use_psp = bool(exc_return & 0x04)
        fp_frame = not bool(exc_return & 0x10)

        # Save current MSP while still in Handler mode (CONTROL.SPSEL == 0)
        saved_msp = uc.reg_read(UC_ARM_REG_SP)
        uc.reg_write(UC_ARM_REG_MSP, saved_msp)

        sp = uc.reg_read(UC_ARM_REG_PSP if use_psp else UC_ARM_REG_MSP)
        raw = bytes(uc.mem_read(sp, 0x68 if fp_frame else 0x20))
        r0, r1, r2, r3, r12, lr, ret_pc, xpsr = struct.unpack_from("<8I", raw, 0)

        if fp_frame:
            svals = struct.unpack_from("<16I", raw, 0x20)
            fpscr = struct.unpack_from("<I", raw, 0x60)[0]
            for sr, sv in zip(S_REGS, svals):
                uc.reg_write(sr, sv)
            uc.reg_write(UC_ARM_REG_FPSCR, fpscr)

        align_pad = 4 if (xpsr & (1 << 9)) else 0
        restored_sp = sp + (0x68 if fp_frame else 0x20) + align_pad

        # 1. Update IPSR / xPSR FIRST so QEMU knows whether we are in Thread (IPSR=0) or Handler mode!
        self.in_handler = not to_thread
        if to_thread:
            self.active_vec = 0
            uc.reg_write(UC_ARM_REG_XPSR, (xpsr & ~0x1FF) | 0x01000000)
        else:
            self.active_vec = xpsr & 0x1FF
            uc.reg_write(UC_ARM_REG_XPSR, xpsr | 0x01000000)

        # 2. Update CONTROL (SPSEL & FPCA)
        ctrl = uc.reg_read(UC_ARM_REG_CONTROL)
        if use_psp:
            ctrl |= 0x2
        else:
            ctrl &= ~0x2
        if fp_frame:
            ctrl |= 0x4
        else:
            ctrl &= ~0x4
        uc.reg_write(UC_ARM_REG_CONTROL, ctrl)

        # 3. Restore banked stack pointers (now SP aliases correctly to PSP in Thread mode)
        if use_psp:
            uc.reg_write(UC_ARM_REG_MSP, saved_msp)
            uc.reg_write(UC_ARM_REG_PSP, restored_sp)
        else:
            uc.reg_write(UC_ARM_REG_MSP, restored_sp)
        uc.reg_write(UC_ARM_REG_SP, restored_sp)

        uc.reg_write(UC_ARM_REG_R0, r0)
        uc.reg_write(UC_ARM_REG_R1, r1)
        uc.reg_write(UC_ARM_REG_R2, r2)
        uc.reg_write(UC_ARM_REG_R3, r3)
        uc.reg_write(UC_ARM_REG_R12, r12)
        uc.reg_write(UC_ARM_REG_LR, lr)

        self.next_pc = (ret_pc | 1)

    def can_take_interrupt(self, priority: int = 0xE0) -> bool:
        if self.in_handler:
            return False
        primask = self.uc.reg_read(UC_ARM_REG_PRIMASK)
        if primask & 1:
            return False
        basepri = self.uc.reg_read(UC_ARM_REG_BASEPRI) & 0xFF
        if basepri != 0 and priority >= basepri:
            return False
        return True

    def trigger_systick(self) -> bool:
        """Fire SysTick if enabled (CSR.ENABLE & CSR.TICKINT)."""
        self.tick_count += 1
        if (self.syst_csr & 0x3) == 0x3:
            self.pending_systick = True
            return True
        return False

    def raise_irq(self, irq_num: int) -> None:
        """Queue an external NVIC IRQ (0-based, vector = 16 + irq_num)."""
        idx = irq_num // 32
        bit = 1 << (irq_num % 32)
        if idx < len(self.nvic_enabled) and (self.nvic_enabled[idx] & bit):
            if irq_num not in self.pending_irqs:
                self.pending_irqs.append(irq_num)

    def service_pending(self, current_pc: int) -> int:
        """If in Thread mode and interrupts unmasked, enter highest-priority pending exception."""
        if not self.in_handler:
            # External IRQs (priority ~0x60)
            if self.pending_irqs and self.can_take_interrupt(0x60):
                irq = self.pending_irqs.pop(0)
                self.irq_count += 1
                self.enter_exception(16 + irq, return_pc=current_pc)
                pc = self.next_pc
                self.next_pc = None
                return pc
            # SysTick (priority 0xE0/0xF0)
            if self.pending_systick and self.can_take_interrupt(0xE0):
                self.pending_systick = False
                self.systick_count += 1
                self.enter_exception(VEC_SYSTICK, return_pc=current_pc)
                pc = self.next_pc
                self.next_pc = None
                return pc
            # PendSV (lowest priority 0xF0)
            if self.pending_pendsv and self.can_take_interrupt(0xF0):
                self.pending_pendsv = False
                self.pendsv_count += 1
                self.enter_exception(VEC_PENDSV, return_pc=current_pc)
                pc = self.next_pc
                self.next_pc = None
                return pc
        return current_pc
