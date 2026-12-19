! All-pairs Gamma-point Berry localization for pbc_loc, without DIIS.
! Input moments include the lattice length factors used by serial22berry.
! Return the real orthogonal transformation, so C only needs updating once.
subroutine berry_dense(nmo, mo_zdip, maxcyc, conv_tol, u, converged)
 use lo_info, only: QPI, HPI, upd_thres
 implicit none
 integer, intent(in) :: nmo, maxcyc
!f2py intent(in) :: nmo, maxcyc
 complex(kind=8), intent(in) :: mo_zdip(3,nmo,nmo)
!f2py depend(nmo) :: mo_zdip
 real(kind=8), intent(in) :: conv_tol
 real(kind=8), intent(out) :: u(nmo,nmo)
!f2py depend(nmo) :: u
 logical, intent(out) :: converged
 integer :: i, j, it, nrot, width
 real(kind=8) :: gain
 real(kind=8), allocatable :: z(:,:,:)

 ! Transpose the same upper triangle used by serial22berry. Each pair
 ! stores Re(x), Im(x), Re(y), Im(y), Re(z), Im(z) contiguously.
 allocate(z(6,nmo,nmo))
 u = 0d0
 do i = 1, nmo
  u(i,i) = 1d0
  do j = i, nmo
   z(1:6:2,j,i) = real(mo_zdip(:,i,j),kind=8)
   z(2:6:2,j,i) = aimag(mo_zdip(:,i,j))
  end do
 end do

 converged = .false.
 width = 64
 do it = 1, maxcyc
  call sweep(width, gain, nrot)
  write(6,'(A,I0,A,ES16.8,A,I0,A,I0)') 'niter=', it, ', sum_change=', &
   gain, ' rotations=', nrot, ' panel=', width
  if(gain < conv_tol) then
   converged = .true.
   call prt_loc_conv_remark(it, maxcyc, 'berry_dense')
   exit
  end if
  ! Sparse late sweeps need fewer barriers. Process a whole row at once.
  width = merge(nmo, 64, nrot < 12*nmo)
 end do

contains

 subroutine sweep(block_size, change, rotations)
!$ use omp_lib, only: omp_get_thread_num, omp_get_num_threads
  implicit none
  integer, intent(in) :: block_size
  real(kind=8), intent(out) :: change
  integer, intent(out) :: rotations
  integer :: row, col, k, first, last, p, start, count, tid, nt, lo, hi
  integer :: active(nmo), done(nmo)
  real(kind=8) :: cosines(nmo), sines(nmo)
  real(kind=8) :: a, b, h, angle, c, s, x, f(6), g(6), r(6), d(6)

  change = 0d0
  rotations = 0
!$omp parallel if(nmo >= 128) private(row,col,k,first,last,p,start,tid,nt,lo,hi,a,b,h,angle,c,s,x,f,g,r,d)
  tid = 0
  nt = 1
!$ tid = omp_get_thread_num()
!$ nt = omp_get_num_threads()
  do row = 1, nmo-1
   do first = row+1, nmo, block_size
    last = min(first+block_size-1, nmo)
    ! Only this panel affects its next pivot. Compute angles in exactly
    ! the same (row,col) order as the serial Jacobi routine.
!$omp master
    count = 0
    do col = first, last
     done(col) = count
     f = z(:,row,row)
     g = z(:,col,col)
     r = z(:,col,row)
     d = f - g
     a = dot_product(r,r) - 0.25d0*dot_product(d,d)
     b = dot_product(d,r)
     h = hypot(a,b)
     if(h + a < upd_thres) cycle
     change = change + (h + a)
     angle = 0.25d0*asin(max(-1d0,min(1d0,b/h)))
     if(a > 0d0) angle = QPI - angle
     if(a < 0d0 .and. b < 0d0) angle = HPI + angle
     if(angle > QPI) angle = angle - HPI
     c = cos(angle)
     s = sin(angle)
     count = count + 1
     done(col) = count
     active(count) = col
     cosines(count) = c
     sines(count) = s
     z(:,row,row) = (c*c)*f + (s*s)*g + (2*(s*c))*r
     z(:,col,col) = (s*s)*f + (c*c)*g - (2*(s*c))*r
     z(:,col,row) = (2*(c*c)-1)*r - (s*c)*d
     do k = col+1, last
      r = z(:,k,row)
      z(:,k,row) = c*r + s*z(:,k,col)
      z(:,k,col) = c*z(:,k,col) - s*r
     end do
    end do
    rotations = rotations + count
!$omp end master
!$omp barrier
    if(count > 0) then
     ! Earlier indices see all rotations. For a pivot inside this panel,
     ! only apply rotations after its own (including skipped pivots).
!$omp do schedule(static,8)
     do k = 1, last-1
      if(k == row) cycle
      start = 1
      if(k >= first) start = done(k) + 1
      if(start > count) cycle
      r = z(:,max(row,k),min(row,k))
      do p = start, count
       col = active(p)
       c = cosines(p)
       s = sines(p)
       g = z(:,col,k)
       z(:,col,k) = c*g - s*r
       r = c*r + s*g
      end do
      z(:,max(row,k),min(row,k)) = r
     end do
!$omp end do nowait
     ! The trailing rows and U are disjoint from the preceding loop.
     lo = last + (nmo-last)*tid/nt + 1
     hi = last + (nmo-last)*(tid+1)/nt
     do p = 1, count
      col = active(p)
      c = cosines(p)
      s = sines(p)
      do k = lo, hi
       r = z(:,k,row)
       z(:,k,row) = c*r + s*z(:,k,col)
       z(:,k,col) = c*z(:,k,col) - s*r
      end do
     end do
     lo = nmo*tid/nt + 1
     hi = nmo*(tid+1)/nt
     do p = 1, count
      col = active(p)
      c = cosines(p)
      s = sines(p)
!$omp simd private(x)
      do k = lo, hi
       x = u(k,row)
       u(k,row) = c*x + s*u(k,col)
       u(k,col) = c*u(k,col) - s*x
      end do
     end do
    end if
!$omp barrier
   end do
  end do
!$omp end parallel
 end subroutine sweep
end subroutine berry_dense
